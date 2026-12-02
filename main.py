# Автор: Корзинов Егор Юрьевич
# Тема ВКР: «Разработка интеллектуальной системы для выявления сотрудников склонных к увольнению»
# Назначение: точка входа для запуска Streamlit-приложения.

from pathlib import Path
import subprocess
import sys


def main():
    project_dir = Path(__file__).resolve().parent
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(project_dir / "app.py"),
    ]
    try:
        subprocess.run(command, cwd=project_dir, check=False)
    except KeyboardInterrupt:
        print("Приложение остановлено.")
    except FileNotFoundError as exc:
        raise SystemExit(
            "Не удалось запустить Streamlit. Установите зависимости из requirements.txt."
        ) from exc


if __name__ == "__main__":
    main()
