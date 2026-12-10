"""Thread-safe cooperative control for a single background agent run."""

import threading


class ExecutionControl:
    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._cancelled = False
        self._paused = False
        self._awaiting_approval = False
        self._finished = False

    @property
    def cancelled(self) -> bool:
        with self._changed:
            return self._cancelled

    @property
    def paused(self) -> bool:
        with self._changed:
            return self._paused

    def is_set(self) -> bool:
        """Event-compatible worker checkpoint used by the harness and model."""
        with self._changed:
            self._changed.wait_for(lambda: not self._paused or self._cancelled or self._finished)
            return self._cancelled

    def pause(self) -> bool:
        with self._changed:
            if self._cancelled or self._finished or self._awaiting_approval:
                return False
            self._paused = True
            return True

    def resume(self) -> bool:
        with self._changed:
            if not self._paused:
                return False
            self._paused = False
            self._changed.notify_all()
            return True

    def begin_approval(self) -> bool:
        with self._changed:
            if self._cancelled or self._finished:
                return False
            # A prompt can race with a pause request. Confirmation is the next checkpoint.
            self._awaiting_approval = True
            self._paused = False
            self._changed.notify_all()
            return True

    def end_approval(self) -> None:
        with self._changed:
            self._awaiting_approval = False

    def cancel(self) -> None:
        with self._changed:
            self._cancelled = True
            self._paused = False
            self._changed.notify_all()

    def finish(self) -> None:
        with self._changed:
            self._finished = True
            self._paused = False
            self._awaiting_approval = False
            self._changed.notify_all()


def guarded_policy(control: ExecutionControl, read_only: bool, *, allow_screen: bool | None = None):
    """Reuse the harness policy and checkpoint every requested tool action."""
    from friday_harness.safety import RiskTier, SafetyDecision, SafetyPolicy

    from .request_context import SCREEN_CONTEXT_DISABLED

    class TaskSafetyPolicy(SafetyPolicy):
        def authorize(self, tool_name, args=None, human_hook=None, context=None, auto_allow_local=True):
            action = self._normalize_tool_name(tool_name)
            if control.is_set():
                return SafetyDecision(
                    False, RiskTier.READ_ONLY, "Task cancelled.", blocked_by_policy=True, action=action,
                )
            if read_only and action not in {"find_files", "list_files", "list_dir", "done", "fail"}:
                return SafetyDecision(
                    False, RiskTier.LOCAL_MUTATION, "This request is limited to listing file names.",
                    blocked_by_policy=True, action=action,
                )
            if allow_screen is False and action in {"screenshot", "take_screenshot", "capture_screen", "capture_desktop"}:
                return SafetyDecision(
                    False, RiskTier.READ_ONLY, SCREEN_CONTEXT_DISABLED,
                    blocked_by_policy=True, action=action,
                )
            decision = super().authorize(tool_name, args, human_hook, context, auto_allow_local)
            if decision.allowed and control.is_set():
                return SafetyDecision(
                    False, decision.tier, "Task cancelled.", blocked_by_policy=True, action=action,
                )
            return decision

    return TaskSafetyPolicy()
