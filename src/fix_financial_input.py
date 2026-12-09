from pathlib import Path
import re
import shutil
path = Path(
    r"D:\FinVoice-AI\src\financial_input_handler.py"
)
content = path.read_text(encoding="utf-8-sig")
replacement = """NUMBER_PATTERN = (
    r"(?:[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}|"
    r"[0-9]{1,3}(?:,[0-9]{3})+|"
    r"[0-9]+)"
    r"(?:\\.[0-9]+)?"
)"""
updated, count = re.subn(
    r"(?ms)^NUMBER_PATTERN\s*=\s*\(.*?^\)",
    lambda match: replacement,
    content,
)
if count != 1:
    raise SystemExit(
        "Correction stopped: pattern not uniquely found."
    )
compile(updated, str(path), "exec")
backup = path.with_suffix(".py.backup")
shutil.copy2(path, backup)
path.write_text(updated, encoding="utf-8")
print("[PASS] Financial number pattern corrected")
print("[PASS] Python syntax validated")
print(f"Backup: {backup}")
