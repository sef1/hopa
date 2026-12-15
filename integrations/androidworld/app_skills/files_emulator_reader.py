"""Read-only exact path status for an explicitly designated disposable AVD."""
import re
import shlex
import subprocess

from .files_delete import PrimaryStorageBinding, _FILE, _SEG

_PRIMARY = re.compile(r'Row: [0-9]+ root_id=primary, title=(?P<title>[^,\r\n]+), document_id=primary:')


def _prove_primary(configured_root, text):
    """Require the canonical external-storage provider root AND the OS name.

    No use of model strings, suffix removal, UI labels by themselves, or other
    volumes. Missing permissions and provider output changes fail closed.
    """
    try:
        if text('am get-current-user') != b'0':
            return None
        roots = text('content query --user 0 --uri content://com.android.externalstorage.documents/root '
                     '--projection root_id:title:document_id').decode('utf-8', errors='strict')
        hits = [line for line in roots.splitlines() if re.search(r'\broot_id=primary(?:,|$)', line)]
        if len(hits) != 1:
            return None
        primary = _PRIMARY.fullmatch(hits[0])
        if primary is None:
            return None
        title = primary.group('title')
        device_name = text('settings get global device_name').decode('utf-8', errors='strict')
        binding = PrimaryStorageBinding(configured_root, title, 'primary', 'primary:')
        if device_name == title and binding.matches(configured_root):
            return binding
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return None


def make_reader(adb, console_port, root_label):
    if not 1024 <= console_port <= 65534 or console_port % 2 or not re.fullmatch(_SEG, root_label):
        raise ValueError('expected an emulator console port and an exact root label')
    prefix = [str(adb), '-s', f'emulator-{console_port}', 'shell', '-T']

    def text(cmd):
        return subprocess.run(prefix + [cmd], capture_output=True, timeout=3, check=True).stdout.strip()

    if text('getprop ro.kernel.qemu') != b'1' or text('getprop sys.boot_completed') != b'1':
        raise ValueError('expected a booted disposable emulator; no phone support')

    def read(root, folder, name):
        if (root != root_label or not re.fullmatch(_SEG, folder) or not re.fullmatch(_FILE, name)
                or name.endswith(('.', ' ')) or folder.endswith(' ')):
            return None
        # Only a separately readable exact parent makes absence meaningful.
        cmd = ('cd /storage/emulated/0 || exit 40; '
               f'd=./{shlex.quote(folder)}; test ! -L "$d" && cd "$d" && test -r . && test -x . || exit 40; '
               f'p=./{shlex.quote(name)}; test ! -L "$p" || exit 41; '
               'if test -f "$p"; then printf present; elif test ! -e "$p"; then printf absent; else exit 42; fi')
        try:
            return {b'present': True, b'absent': False}.get(text(cmd))
        except (OSError, subprocess.SubprocessError):
            return None

    read.primary_binding = _prove_primary(root_label, text)
    return read
