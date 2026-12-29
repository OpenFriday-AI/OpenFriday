Name:           openfriday
Version:        %{?_version}%{!?_version:0.4.3}
Release:        1%{?dist}
Summary:        Offline-first multimodal desktop AI assistant with OLED sidebar UI

License:        LicenseRef-MITNC-1.0
URL:            https://github.com/OpenFriday-AI/OpenFriday

Requires:       mesa-libGL
Requires:       mesa-libEGL
Requires:       libxkbcommon-x11
Requires:       xcb-util-cursor
Requires:       portaudio
Requires:       alsa-lib
Requires:       dbus-libs
Requires:       mesa-vulkan-drivers
Recommends:     xdg-desktop-portal
Recommends:     bubblewrap

%description
OpenFriday is an offline-first multimodal desktop AI assistant featuring a
native PyQt6 OLED monochrome sidebar UI, local GGUF inference via llama.cpp,
live voice mode, and multi-agent desktop automation.

%install
mkdir -p %{buildroot}/opt/openfriday
mkdir -p %{buildroot}%{_bindir}
mkdir -p %{buildroot}/usr/lib/udev/rules.d
mkdir -p %{buildroot}/usr/lib/modules-load.d
mkdir -p %{buildroot}%{_datadir}/applications
mkdir -p %{buildroot}%{_datadir}/icons/hicolor/scalable/apps
mkdir -p %{buildroot}%{_datadir}/dbus-1/services
mkdir -p %{buildroot}%{_datadir}/metainfo

install -m 0755 %{_sourcedir}/Friday %{buildroot}/opt/openfriday/Friday
install -m 0755 %{_sourcedir}/download_models.py %{buildroot}/opt/openfriday/download_models.py
install -m 0755 %{_sourcedir}/install_llama_cpp.py %{buildroot}/opt/openfriday/install_llama_cpp.py
install -m 0755 %{_sourcedir}/check_permissions.py %{buildroot}/opt/openfriday/check_permissions.py
install -m 0644 %{_sourcedir}/os_permissions.py %{buildroot}/opt/openfriday/os_permissions.py
install -m 0755 %{_sourcedir}/setup_uinput.sh %{buildroot}/opt/openfriday/setup_uinput.sh
install -m 0644 %{_sourcedir}/80-openfriday-uinput.rules %{buildroot}/usr/lib/udev/rules.d/80-openfriday-uinput.rules
install -m 0644 %{_sourcedir}/openfriday-uinput.conf %{buildroot}/usr/lib/modules-load.d/openfriday-uinput.conf

cat > %{buildroot}%{_bindir}/openfriday <<'EOF'
#!/usr/bin/env bash
exec /opt/openfriday/Friday "$@"
EOF
chmod 0755 %{buildroot}%{_bindir}/openfriday
ln -sf openfriday %{buildroot}%{_bindir}/friday-ui

install -m 0644 %{_sourcedir}/io.friday.assistant.desktop %{buildroot}%{_datadir}/applications/io.friday.assistant.desktop
install -m 0644 %{_sourcedir}/io.friday.assistant.svg %{buildroot}%{_datadir}/icons/hicolor/scalable/apps/io.friday.assistant.svg
install -m 0644 %{_sourcedir}/org.friday.Assistant.service %{buildroot}%{_datadir}/dbus-1/services/org.friday.Assistant.service
if [ -f %{_sourcedir}/io.friday.assistant.metainfo.xml ]; then
    install -m 0644 %{_sourcedir}/io.friday.assistant.metainfo.xml %{buildroot}%{_datadir}/metainfo/io.friday.assistant.metainfo.xml
fi

%post
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database %{_datadir}/applications >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t %{_datadir}/icons/hicolor >/dev/null 2>&1 || true
fi
if command -v modprobe >/dev/null 2>&1; then
    modprobe uinput >/dev/null 2>&1 || true
fi
if command -v udevadm >/dev/null 2>&1; then
    udevadm control --reload-rules >/dev/null 2>&1 || true
    udevadm trigger --subsystem-match=misc --sysname-match=uinput >/dev/null 2>&1 || true
fi

%files
/opt/openfriday/Friday
/opt/openfriday/download_models.py
/opt/openfriday/install_llama_cpp.py
/opt/openfriday/check_permissions.py
/opt/openfriday/os_permissions.py
/opt/openfriday/setup_uinput.sh
/usr/lib/udev/rules.d/80-openfriday-uinput.rules
/usr/lib/modules-load.d/openfriday-uinput.conf
%{_bindir}/openfriday
%{_bindir}/friday-ui
%{_datadir}/applications/io.friday.assistant.desktop
%{_datadir}/icons/hicolor/scalable/apps/io.friday.assistant.svg
%{_datadir}/dbus-1/services/org.friday.Assistant.service
%{_datadir}/metainfo/io.friday.assistant.metainfo.xml

%changelog
* Thu Dec 10 2026 OpenFriday Contributors <maintainers@openfriday.dev> - 0.2.0-1
- Initial OpenFriday v0.2 release package
