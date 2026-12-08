from pathlib import Path
from urllib.request import urlopen
BASE_URL = "https://raw.githubusercontent.com/AKlimovUrfu/lab2/main/"
DATA_FILES = ("titanic.csv", "brainsize.txt")
def ensure_data():
    root = Path(__file__).resolve().parent
    for filename in DATA_FILES:
        path = root / filename
        if path.exists() and path.stat().st_size:
            print(f"[OK] {filename} уже загружен.")
            continue
        print(f"Загружаю {filename}...")
        try:
            with urlopen(BASE_URL + filename, timeout=30) as response:
                content = response.read()
            if not content: raise RuntimeError("сервер вернул пустой файл")
            path.write_bytes(content)
            print(f"[OK] {filename}: {len(content)} байт.")
        except Exception as exc:
            raise RuntimeError(f"Не удалось загрузить {filename}. Проверьте интернет и доступность GitHub: {exc}") from exc
if __name__ == "__main__":
    ensure_data()
