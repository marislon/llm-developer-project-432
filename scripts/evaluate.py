"""Запуск оценки качества генерации карточек товаров."""
import argparse
import asyncio
from pathlib import Path

from app.core.db import connection, pool
from app.services.evaluation import (
    build_report,
    evaluate_dataset,
    load_golden_cards,
    save_report,
)


def parse_args() -> argparse.Namespace:
    """Обработать аргументы командной строки."""
    parser = argparse.ArgumentParser(
        description="Оценка качества генерации карточек товаров",
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Оценить полный эталонный набор документов",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/evaluation.json"),
        help="Путь к файлу итогового отчёта",
    )

    return parser.parse_args()

def print_report(report: dict) -> None:
    """Вывести результаты оценки в консоль."""

    def format_metric(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.2%}"

    print("\nРезультаты оценки качества")
    print("-" * 100)

    print(
        f"{'Документ':<28}"
        f"{'Статус':<12}"
        f"{'Характеристики':>20}"
        f"{'Цитирование':>20}"
        f"{'Обоснованность':>20}"
    )

    print("-" * 100)

    for result in report["documents"]:
        print(
            f"{result['filename']:<28}"
            f"{result['status']:<12}"
            f"{format_metric(result['characteristics_accuracy']):>20}"
            f"{format_metric(result['citation_accuracy']):>20}"
            f"{format_metric(result['groundedness']):>20}"
        )

    summary = report["summary"]

    print("-" * 100)

    print(
        f"{'Среднее':<40}"
        f"{format_metric(summary['mean_characteristics_accuracy']):>20}"
        f"{format_metric(summary['mean_citation_accuracy']):>20}"
        f"{format_metric(summary['mean_groundedness']):>20}"
    )

async def main() -> None:
    """Выполнить оценку и сохранить отчёт."""
    args = parse_args()
    golden_cards = load_golden_cards()

    pool().open()

    try:
        with connection() as conn:
            conn.autocommit = True

            results = await evaluate_dataset(
                conn,
                golden_cards,
                full=args.full,
            )

        report = build_report(results)

        save_report(
            report,
            args.output,
        )

        print_report(report)

        print(f"\nОтчёт сохранён: {args.output}")

    finally:
        pool().close()


if __name__ == "__main__":
    asyncio.run(main())
