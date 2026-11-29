#!/usr/bin/env python3
"""
Unit and Integration Tests for Model Downloader (scripts/download_models.py)
===========================================================================
Tests:
1. Argument parser validation (--help, --dry-run, --force, --skip-hash, --models-dir, --model-only, --no-resume, --quiet).
2. Dry-run execution against local and temporary model directories (returns exit code 0).
3. SHA-256 chunked calculation and prefix matching against test files and documented manifest.
4. HTTP Range header construction and resume logic (HTTP 206 vs 200 vs 416).
5. File permission enforcement: read-only (0444 / S_IREAD) and make_writable.
6. Disk space verification logic and edge conditions.
7. Helper formatting utilities (format_bytes, format_seconds).
8. End-to-end mocked download execution with checksum validation.
"""

import io
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import urllib.error

import scripts.download_models as dm
from scripts.download_models import (
    CHUNK_SIZE,
    DEFAULT_MODELS_DIR,
    MODELS_MANIFEST,
    ProgressBar,
    compute_sha256,
    download_file_with_resume,
    execute_dry_run,
    format_bytes,
    format_seconds,
    main,
    make_writable,
    matches_expected_hash,
    set_read_only,
)


class TestArgumentParsing(unittest.TestCase):
    """Test CLI arguments and help flags."""

    def test_help_flag_exits_zero(self):
        with self.assertRaises(SystemExit) as cm:
            with patch("sys.stdout", new_callable=io.StringIO):
                main(["--help"])
        self.assertEqual(cm.exception.code, 0)

    def test_short_help_flag_exits_zero(self):
        with self.assertRaises(SystemExit) as cm:
            with patch("sys.stdout", new_callable=io.StringIO):
                main(["-h"])
        self.assertEqual(cm.exception.code, 0)

    def test_invalid_argument_exits_two(self):
        with self.assertRaises(SystemExit) as cm:
            with patch("sys.stderr", new_callable=io.StringIO):
                main(["--non-existent-option"])
        self.assertEqual(cm.exception.code, 2)

    def test_invalid_model_only_choice_exits_two(self):
        with self.assertRaises(SystemExit) as cm:
            with patch("sys.stderr", new_callable=io.StringIO):
                main(["--model-only", "invalid_choice"])
        self.assertEqual(cm.exception.code, 2)


class TestFormattingUtilities(unittest.TestCase):
    """Test byte and duration formatting helpers."""

    def test_format_bytes(self):
        self.assertEqual(format_bytes(500), "500 B")
        self.assertEqual(format_bytes(1024), "1.0 KB")
        self.assertEqual(format_bytes(1536), "1.5 KB")
        self.assertEqual(format_bytes(1024 * 1024), "1.0 MB")
        self.assertEqual(format_bytes(2.5 * 1024 * 1024 * 1024), "2.50 GB")

    def test_format_seconds(self):
        self.assertEqual(format_seconds(-5), "--:--")
        self.assertEqual(format_seconds(86400 * 10), "--:--")
        self.assertEqual(format_seconds(45), "00:45")
        self.assertEqual(format_seconds(125), "02:05")
        self.assertEqual(format_seconds(3665), "01:01:05")


class TestHashCalculationAndMatching(unittest.TestCase):
    """Test SHA-256 chunked calculation and prefix matching."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.test_file = Path(self.temp_dir.name) / "sample.bin"
        # "Hello OpenFriday!" payload
        self.payload = b"Hello OpenFriday!"
        # sha256("Hello OpenFriday!") = f522a43620532daaa0cb875fdc8212c3bfcf116ae5ec993719741cdb3de1905f
        self.test_file.write_bytes(self.payload)
        self.expected_hash = "f522a43620532daaa0cb875fdc8212c3bfcf116ae5ec993719741cdb3de1905f"

    def tearDown(self):
        make_writable(self.test_file)
        self.temp_dir.cleanup()

    def test_compute_sha256_quiet(self):
        result = compute_sha256(self.test_file, quiet=True)
        self.assertEqual(result, self.expected_hash)

    def test_compute_sha256_interactive(self):
        with patch("sys.stdout", new_callable=io.StringIO):
            result = compute_sha256(self.test_file, quiet=False)
        self.assertEqual(result, self.expected_hash)

    def test_matches_expected_hash_full(self):
        self.assertTrue(matches_expected_hash(self.expected_hash, self.expected_hash, "f522a436"))
        self.assertTrue(matches_expected_hash(self.expected_hash.upper(), self.expected_hash, "f522a436"))

    def test_matches_expected_hash_prefix(self):
        # Even if full hash is different (e.g. dummy placeholder), prefix matches
        self.assertTrue(matches_expected_hash(self.expected_hash, "other_full_hash", "f522a436"))
        self.assertTrue(matches_expected_hash(self.expected_hash, "other_full_hash", "F522A436"))

    def test_matches_expected_hash_mismatch(self):
        self.assertFalse(matches_expected_hash(self.expected_hash, "different_full", "wrong_prefix"))


class TestPermissionsEnforcement(unittest.TestCase):
    """Test read-only (0444) and make_writable permissions."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = Path(self.temp_dir.name) / "test_perm.bin"
        self.file_path.write_text("permission test content")

    def tearDown(self):
        make_writable(self.file_path)
        self.temp_dir.cleanup()

    def test_set_read_only_and_make_writable(self):
        set_read_only(self.file_path)

        if os.name != "nt":
            mode = self.file_path.stat().st_mode
            # Owner write permission should NOT be set
            self.assertEqual(mode & stat.S_IWUSR, 0)
            # Read permissions should be set
            self.assertNotEqual(mode & stat.S_IRUSR, 0)

        # Making writable restores write permission
        make_writable(self.file_path)
        mode = self.file_path.stat().st_mode
        self.assertNotEqual(mode & stat.S_IWUSR, 0)

    def test_set_read_only_catches_os_error_gracefully(self):
        with patch("os.chmod", side_effect=OSError("Permission denied")):
            with patch("sys.stderr", new_callable=io.StringIO) as fake_err:
                set_read_only(self.file_path)
                self.assertIn("Warning: Unable to set read-only permissions", fake_err.getvalue())


class TestDryRunExecution(unittest.TestCase):
    """Test dry-run mode inspecting local files and disk space."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.models_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_dry_run_all_models_missing(self):
        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            exit_code = main(["--dry-run", "--models-dir", str(self.models_dir)])
            self.assertEqual(exit_code, 0)
            output = fake_out.getvalue()
            self.assertIn("Dry-Run Status", output)
            self.assertIn("LFM3-Omni-2B-Q4_K_M.gguf", output)
            self.assertIn("mmproj-LFM3-Omni-2B-Q4_K_M.gguf", output)
            self.assertIn("Missing", output)

    def test_dry_run_model_only_backbone(self):
        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            exit_code = main(["--dry-run", "--models-dir", str(self.models_dir), "--model-only", "backbone"])
            self.assertEqual(exit_code, 0)
            output = fake_out.getvalue()
            self.assertIn("LFM3-Omni-2B-Q4_K_M.gguf", output)
            self.assertNotIn("mmproj-LFM3-Omni-2B-Q4_K_M.gguf", output)

    def test_dry_run_with_existing_valid_file(self):
        # Create a mock file with exact size and valid hash
        backbone_meta = MODELS_MANIFEST["backbone"]
        mock_file = self.models_dir / backbone_meta["filename"]
        mock_file.write_bytes(b"A" * 1024)

        with patch.dict(MODELS_MANIFEST["backbone"], {"size": 1024}):
            with patch("scripts.download_models.compute_sha256", return_value=backbone_meta["sha256"]):
                with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
                    exit_code = execute_dry_run(self.models_dir, ["backbone"])
                    self.assertEqual(exit_code, 0)
                    output = fake_out.getvalue()
                    self.assertIn("Ready (Verified)", output)

    def test_dry_run_with_existing_size_mismatch(self):
        backbone_meta = MODELS_MANIFEST["backbone"]
        mock_file = self.models_dir / backbone_meta["filename"]
        mock_file.write_bytes(b"A" * 50)  # Mismatched size

        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            exit_code = execute_dry_run(self.models_dir, ["backbone"])
            self.assertEqual(exit_code, 0)
            output = fake_out.getvalue()
            self.assertIn("Size mismatch", output)

    def test_dry_run_insufficient_disk_space(self):
        # Mock disk free space to 10 bytes
        mock_usage = MagicMock(free=10, total=1000)
        with patch("shutil.disk_usage", return_value=mock_usage):
            with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
                exit_code = execute_dry_run(self.models_dir, ["backbone"])
                self.assertEqual(exit_code, 1)
                self.assertIn("Insufficient disk space", fake_out.getvalue())


class TestHttpRangeAndResume(unittest.TestCase):
    """Test HTTP Range header construction, partial resume, and fallback."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.models_dir = Path(self.temp_dir.name)
        self.target_file = self.models_dir / "test_model.gguf"
        self.part_file = self.models_dir / "test_model.gguf.part"

    def tearDown(self):
        make_writable(self.part_file)
        make_writable(self.target_file)
        self.temp_dir.cleanup()

    def test_resume_with_http_206_partial_content(self):
        """When .part file exists and server returns 206, append to existing file."""
        # Create .part file with 200 initial bytes
        initial_data = b"X" * 200
        self.part_file.write_bytes(initial_data)

        remaining_data = b"Y" * 300
        total_size = 500

        mock_resp = MagicMock()
        mock_resp.status = 206
        mock_resp.read.side_effect = [remaining_data, b""]
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
            success = download_file_with_resume(
                url="https://example.com/test_model.gguf",
                target_file=self.target_file,
                expected_size=total_size,
                allow_resume=True,
                quiet=True,
            )
            self.assertTrue(success)

            # Check Range header in request
            req_arg = mock_urlopen.call_args[0][0]
            self.assertEqual(req_arg.headers.get("Range"), "bytes=200-")

            # Check combined file contents
            self.assertEqual(self.part_file.read_bytes(), initial_data + remaining_data)

    def test_server_returns_200_restarts_from_zero(self):
        """When server returns 200 despite Range request, rewrite file cleanly."""
        initial_data = b"X" * 200
        self.part_file.write_bytes(initial_data)

        full_data = b"Z" * 500
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.side_effect = [full_data, b""]
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            success = download_file_with_resume(
                url="https://example.com/test_model.gguf",
                target_file=self.target_file,
                expected_size=500,
                allow_resume=True,
                quiet=True,
            )
            self.assertTrue(success)
            self.assertEqual(self.part_file.read_bytes(), full_data)

    def test_oversized_part_file_is_reset(self):
        """When .part file is larger than expected size, delete and restart."""
        self.part_file.write_bytes(b"X" * 1000)

        full_data = b"M" * 500
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.side_effect = [full_data, b""]
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp) as mock_urlopen:
            success = download_file_with_resume(
                url="https://example.com/test_model.gguf",
                target_file=self.target_file,
                expected_size=500,
                allow_resume=True,
                quiet=True,
            )
            self.assertTrue(success)
            req_arg = mock_urlopen.call_args[0][0]
            self.assertNotIn("Range", req_arg.headers)
            self.assertEqual(self.part_file.read_bytes(), full_data)

    def test_http_416_range_completed_returns_true(self):
        """HTTP 416 returns True if .part file is already fully downloaded."""
        self.part_file.write_bytes(b"X" * 500)

        err_416 = urllib.error.HTTPError(
            url="https://example.com/test.gguf",
            code=416,
            msg="Requested Range Not Satisfiable",
            hdrs={},
            fp=None,
        )

        with patch("urllib.request.urlopen", side_effect=err_416):
            success = download_file_with_resume(
                url="https://example.com/test.gguf",
                target_file=self.target_file,
                expected_size=500,
                allow_resume=True,
                quiet=True,
            )
            self.assertTrue(success)

    def test_http_416_incomplete_returns_false(self):
        """HTTP 416 returns False if .part file size does not match expected size."""
        self.part_file.write_bytes(b"X" * 100)

        err_416 = urllib.error.HTTPError(
            url="https://example.com/test.gguf",
            code=416,
            msg="Requested Range Not Satisfiable",
            hdrs={},
            fp=None,
        )

        with patch("urllib.request.urlopen", side_effect=err_416):
            with patch("sys.stderr", new_callable=io.StringIO):
                success = download_file_with_resume(
                    url="https://example.com/test.gguf",
                    target_file=self.target_file,
                    expected_size=500,
                    allow_resume=True,
                    quiet=True,
                )
                self.assertFalse(success)

    def test_network_failure_returns_false(self):
        """URLError triggers clean failure return."""
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection refused")):
            with patch("sys.stderr", new_callable=io.StringIO):
                success = download_file_with_resume(
                    url="https://example.com/test.gguf",
                    target_file=self.target_file,
                    expected_size=500,
                    allow_resume=True,
                    quiet=True,
                )
                self.assertFalse(success)


class TestFullDownloadLifecycle(unittest.TestCase):
    """Test full execution of main() with mocked network, hashing, and permissions."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.models_dir = Path(self.temp_dir.name)

    def tearDown(self):
        for f in self.models_dir.glob("*"):
            make_writable(f)
        self.temp_dir.cleanup()

    def test_main_download_with_matching_checksum(self):
        """Full simulated download succeeds with exit code 0 and read-only file."""
        dummy_content = b"LiquidAI Foundation Model Weights Mock"
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.side_effect = [dummy_content, b""]
        mock_resp.__enter__.return_value = mock_resp

        with patch.dict(MODELS_MANIFEST["projector"], {"size": len(dummy_content)}):
            with patch("urllib.request.urlopen", return_value=mock_resp):
                with patch("scripts.download_models.compute_sha256", return_value=MODELS_MANIFEST["projector"]["sha256"]):
                    exit_code = main([
                        "--models-dir", str(self.models_dir),
                        "--model-only", "projector",
                        "--quiet",
                    ])
                    self.assertEqual(exit_code, 0)

                    target_file = self.models_dir / MODELS_MANIFEST["projector"]["filename"]
                    self.assertTrue(target_file.exists())
                    self.assertEqual(target_file.read_bytes(), dummy_content)

                    # Verify read-only permission was applied
                    if os.name != "nt":
                        mode = target_file.stat().st_mode
                        self.assertEqual(mode & stat.S_IWUSR, 0)

    def test_main_download_checksum_mismatch_fails_and_cleans_part(self):
        """Mismatched checksum causes exit code 1 and removes corrupted .part file."""
        dummy_content = b"Corrupted Data"
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.side_effect = [dummy_content, b""]
        mock_resp.__enter__.return_value = mock_resp

        with patch.dict(MODELS_MANIFEST["projector"], {"size": len(dummy_content)}):
            with patch("urllib.request.urlopen", return_value=mock_resp):
                with patch("scripts.download_models.compute_sha256", return_value="bad_hash_12345"):
                    with patch("sys.stderr", new_callable=io.StringIO):
                        exit_code = main([
                            "--models-dir", str(self.models_dir),
                            "--model-only", "projector",
                            "--quiet",
                        ])
                        self.assertEqual(exit_code, 1)

                        part_file = self.models_dir / f"{MODELS_MANIFEST['projector']['filename']}.part"
                        self.assertFalse(part_file.exists())

    def test_main_existing_file_verified_skips_download(self):
        """Pre-existing valid file is detected, verified, and not redownloaded."""
        backbone_meta = MODELS_MANIFEST["backbone"]
        target_file = self.models_dir / backbone_meta["filename"]
        target_file.write_bytes(b"Pre-existing model data")

        with patch.dict(MODELS_MANIFEST["backbone"], {"size": len(b"Pre-existing model data")}):
            with patch("scripts.download_models.compute_sha256", return_value=backbone_meta["sha256"]):
                with patch("urllib.request.urlopen") as mock_urlopen:
                    exit_code = main([
                        "--models-dir", str(self.models_dir),
                        "--model-only", "backbone",
                        "--quiet",
                    ])
                    self.assertEqual(exit_code, 0)
                    mock_urlopen.assert_not_called()

    def test_main_existing_file_skip_hash_flag(self):
        """--skip-hash skips SHA-256 calculation on existing file."""
        backbone_meta = MODELS_MANIFEST["backbone"]
        target_file = self.models_dir / backbone_meta["filename"]
        target_file.write_bytes(b"Pre-existing model data")

        with patch.dict(MODELS_MANIFEST["backbone"], {"size": len(b"Pre-existing model data")}):
            with patch("scripts.download_models.compute_sha256") as mock_sha:
                with patch("urllib.request.urlopen") as mock_urlopen:
                    exit_code = main([
                        "--models-dir", str(self.models_dir),
                        "--model-only", "backbone",
                        "--skip-hash",
                        "--quiet",
                    ])
                    self.assertEqual(exit_code, 0)
                    mock_sha.assert_not_called()
                    mock_urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
