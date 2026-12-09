from pathlib import Path
import shutil
path = Path(
    r"D:\FinVoice-AI\src\evaluate_complaint_service.py"
)
content = path.read_text(encoding="utf-8-sig")
if "\u00e0\u00a4" not in content and "\u00e0\u00a6" not in content:
    print("Expected corruption pattern not found.")
    raise SystemExit(1)
backup = path.with_suffix(".py.encoding_backup")
shutil.copy2(path, backup)
repaired_bytes = bytearray()
for char in content:
    try:
        repaired_bytes.extend(char.encode("cp1252"))
    except UnicodeEncodeError:
        if 128 <= ord(char) <= 159:
            repaired_bytes.append(ord(char))
        else:
            raise
repaired = repaired_bytes.decode("utf-8")
compile(repaired, str(path), "exec")
path.write_text(repaired, encoding="utf-8")
print("[PASS] UTF-8 encoding repaired")
print("[PASS] Python syntax validated")
print(f"Backup: {backup}")
