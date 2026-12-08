from pathlib import Path
import subprocess, sys
from pprint import pprint
from download_data import ensure_data
from pandas_tasks import analyze_titanic
from correlation_tasks import analyze_brain_correlations
from grader_contracts.pandas_tasks import TitanicInput
from grader_contracts.correlation_tasks import BrainDataInput
ROOT=Path(__file__).resolve().parent
def show_titanic():
    r=analyze_titanic(TitanicInput(str(ROOT/"titanic.csv")))
    print("\n========== ЧАСТЬ 1. TITANIC ==========")
    print("Количество пассажиров:",r.row_count); print("\nПропуски по столбцам:"); pprint(r.missing_by_column)
    print("\nПассажиров старше 30 лет:",r.adults_over_30_count)
    print("\nСредний возраст по классам:"); pprint(r.mean_age_by_pclass)
    print("\nДоля выживших по классам:"); pprint(r.survival_rate_by_pclass)
    print("\nПять самых высоких тарифов:"); pprint(r.highest_fares)
def show_brain():
    r=analyze_brain_correlations(BrainDataInput(str(ROOT/"brainsize.txt")))
    print("\n========== ЧАСТЬ 2. BRAIN SIZE ==========")
    print("Мужчин:",r.men_count," Женщин:",r.women_count)
    print("\nКорреляции у женщин:"); pprint(r.women_mri_correlation)
    print("\nКорреляции у мужчин:"); pprint(r.men_mri_correlation)
    print("\nСамый сильный признак:",r.strongest_mri_feature)
def main():
    while True:
        print("\n"+"="*48+"\nЛАБОРАТОРНАЯ РАБОТА №2 — PANDAS И КОРРЕЛЯЦИИ\n"+"="*48)
        print("1 — Анализ Titanic\n2 — Корреляционный анализ Brain Size\n3 — Обе части\n4 — Построить графики\n5 — Запустить тесты\n0 — Выход")
        choice=input("\nВыберите действие: ").strip()
        if choice=="0": print("Работа программы завершена."); break
        if choice=="5":
            subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],cwd=ROOT,check=False); continue
        if choice not in {"1","2","3","4"}: print("Нет такого пункта."); continue
        try:
            if choice in {"1","2","3"}: ensure_data()
            if choice in {"1","3"}: show_titanic()
            if choice in {"2","3"}: show_brain()
            if choice=="4":
                from visualize import main as plot_main
                plot_main()
        except Exception as exc: print("\nОшибка:",exc)
if __name__=="__main__": main()
