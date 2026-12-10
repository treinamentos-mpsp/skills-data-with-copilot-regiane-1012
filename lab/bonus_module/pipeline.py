"""Orquestra a leitura, limpeza, validação e exportação dos dados do bônus."""

import argparse
import logging
import math
from os import PathLike
from pathlib import Path
from typing import Callable

import pandas as pd

from lab.eda_module.analysis import missing_values_report, rating_stats_by_variety
from lab.pandas_module.transformations import clean_ratings, load_wines


logger = logging.getLogger(__name__)

LAB_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_PATH = LAB_DIR / "data" / "train_sample.csv"
DEFAULT_OUTPUT_DIR = LAB_DIR / "outputs" / "bonus"
SUMMARY_CSV_PATH = DEFAULT_OUTPUT_DIR / "summary.csv"
SUMMARY_MARKDOWN_PATH = DEFAULT_OUTPUT_DIR / "summary.md"
REQUIRED_COLUMNS = {"name", "region", "variety", "rating", "notes"}


def run_pipeline(
	input_path: str | PathLike[str],
	output_path: str | PathLike[str],
	*,
	remove_invalid_ratings: Callable[[pd.DataFrame], pd.DataFrame],
	fill_unknown_varieties: Callable[[pd.DataFrame], pd.DataFrame],
	validate_data: Callable[[pd.DataFrame], object],
	variety_column: str = "variety",
	read_data: Callable[[str | PathLike[str]], pd.DataFrame] = pd.read_csv,
	export_data: Callable[[pd.DataFrame, str | PathLike[str]], object] | None = None,
) -> pd.DataFrame:
	"""Executa as funções de limpeza existentes em cópias dos dados.

	Exceções não são suprimidas: falhas de leitura, transformação, validação
	ou exportação são propagadas para que o processo termine com código não zero.
	"""
	data = read_data(input_path)
	if not isinstance(data, pd.DataFrame):
		raise TypeError("A função de leitura deve retornar um pandas.DataFrame.")
	data = data.copy(deep=True)
	logger.info("Registros lidos: %d", len(data))

	rated_data = remove_invalid_ratings(data.copy(deep=True))
	if not isinstance(rated_data, pd.DataFrame):
		raise TypeError("A função de remoção de ratings deve retornar um DataFrame.")
	ratings_removed = len(data) - len(rated_data)
	if ratings_removed < 0:
		raise ValueError("A remoção de ratings aumentou a quantidade de registros.")
	logger.info("Ratings removidos: %d", ratings_removed)

	if variety_column not in rated_data.columns:
		raise ValueError(f"Coluna de variedades '{variety_column}' não encontrada.")
	varieties_before = rated_data[variety_column]
	missing_before = (
		varieties_before.isna()
		| varieties_before.astype("string").str.strip().eq("")
	).to_numpy()

	transformed = fill_unknown_varieties(rated_data.copy(deep=True))
	if not isinstance(transformed, pd.DataFrame):
		raise TypeError("A função de preenchimento de variedades deve retornar um DataFrame.")
	if len(transformed) != len(rated_data):
		raise ValueError("O preenchimento de variedades não deve alterar o número de registros.")
	if variety_column not in transformed.columns:
		raise ValueError(f"A coluna de variedades '{variety_column}' foi removida.")

	is_unknown = (
		transformed[variety_column]
		.astype("string")
		.str.strip()
		.str.casefold()
		.eq("unknown")
		.to_numpy()
	)
	varieties_filled = int((missing_before & is_unknown).sum())
	logger.info("Variedades preenchidas com Unknown: %d", varieties_filled)

	validation_result = validate_data(transformed.copy(deep=True))
	if validation_result is False:
		raise ValueError("Os dados transformados não passaram na validação; exportação cancelada.")

	if export_data is None:
		transformed.to_csv(output_path, index=False)
	else:
		export_data(transformed.copy(deep=True), output_path)
	return transformed


def _adapt_summary(stats: pd.DataFrame, expected_rows: int) -> pd.DataFrame:
	"""Adapta e valida a agregação por variedade antes da exportação."""
	if "variety" not in stats.columns and stats.index.name == "variety":
		stats = stats.reset_index()
	if "variety" not in stats.columns:
		raise ValueError("A agregação não contém a coluna 'variety'.")
	if not {"count", "mean"}.issubset(stats.columns):
		raise ValueError("A agregação deve conter as colunas 'count' e 'mean'.")

	summary = stats.loc[:, ["variety", "count", "mean"]].rename(
		columns={"count": "wine_count", "mean": "avg_rating"}
	)
	if summary["variety"].isna().any() or summary["variety"].duplicated().any():
		raise ValueError("Cada variedade deve aparecer uma única vez e não pode ser nula.")

	counts = pd.to_numeric(summary["wine_count"], errors="raise")
	averages = pd.to_numeric(summary["avg_rating"], errors="raise").astype(float)
	if counts.isna().any() or not counts.map(math.isfinite).all():
		raise ValueError("A contagem por variedade deve conter valores finitos.")
	if (counts < 0).any() or (counts % 1 != 0).any():
		raise ValueError("A contagem por variedade deve conter inteiros não negativos.")
	if not averages.map(math.isfinite).all():
		raise ValueError("As médias por variedade devem conter valores finitos.")

	summary["wine_count"] = counts.astype("int64")
	summary["avg_rating"] = averages
	if int(summary["wine_count"].sum()) != expected_rows:
		raise ValueError("A soma de wine_count não conserva as linhas após a limpeza.")

	return (
		summary.sort_values(
			["wine_count", "variety"],
			ascending=[False, True],
		)
		.reset_index(drop=True)
		.loc[:, ["variety", "wine_count", "avg_rating"]]
	)


def _escape_markdown_cell(value: object) -> str:
	"""Escapa delimitadores e quebras de linha para manter cada valor numa célula."""
	return (
		str(value)
		.replace("\\", "\\\\")
		.replace("|", "\\|")
		.replace("\r\n", "<br>")
		.replace("\r", "<br>")
		.replace("\n", "<br>")
	)


def _render_markdown(
	summary: pd.DataFrame,
	input_rows: int,
	output_rows: int,
	ratings_removed: int,
	varieties_filled: int,
) -> str:
	rows = [
		"| variety | wine_count | avg_rating |",
		"| --- | ---: | ---: |",
	]
	for variety, wine_count, avg_rating in summary.itertuples(index=False, name=None):
		rows.append(
			f"| {_escape_markdown_cell(variety)} | {wine_count} | {avg_rating:.2f} |"
		)

	return "\n".join(
		[
			"# Resumo do ETL de vinhos",
			"",
			f"- Linhas de entrada: {input_rows}",
			f"- Linhas após limpeza: {output_rows}",
			f"- Ratings removidos: {ratings_removed}",
			f"- Variedades preenchidas com `Unknown`: {varieties_filled}",
			"",
			*rows,
			"",
		]
	)


def run_etl(
	input_path: str | PathLike[str] = DEFAULT_INPUT_PATH,
	output_dir: str | PathLike[str] = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
	"""Executa o ETL e exporta o resumo CSV e Markdown após validar os dados."""
	output_directory = Path(output_dir)
	for stale_output in (
		output_directory / "summary.csv",
		output_directory / "summary.md",
	):
		stale_output.unlink(missing_ok=True)

	source_path = Path(input_path)
	if not source_path.is_file():
		raise FileNotFoundError(f"Arquivo de entrada não encontrado: {source_path}")

	data = load_wines(str(source_path))
	if data.empty:
		raise ValueError("O arquivo de entrada não contém registros.")
	missing_columns = REQUIRED_COLUMNS - set(data.columns)
	if missing_columns:
		missing_names = ", ".join(sorted(missing_columns))
		raise ValueError(f"Colunas obrigatórias ausentes: {missing_names}.")

	input_rows = len(data)
	logger.info("Linhas de entrada: %d", input_rows)
	logger.info("Valores ausentes antes da transformação: %s", missing_values_report(data).to_dict())

	cleaned = clean_ratings(data)
	ratings_removed = input_rows - len(cleaned)
	if ratings_removed < 0:
		raise ValueError("A limpeza de ratings aumentou a quantidade de registros.")
	logger.info("Ratings removidos: %d", ratings_removed)
	if cleaned.empty:
		raise ValueError("Nenhum registro válido restou após a limpeza de ratings.")

	prepared = cleaned.copy()
	varieties = prepared["variety"].astype("string").str.strip()
	missing_varieties = varieties.isna() | varieties.eq("")
	varieties_filled = int(missing_varieties.sum())
	prepared["variety"] = varieties.mask(missing_varieties, "Unknown")
	logger.info("Variedades preenchidas com Unknown: %d", varieties_filled)

	if not pd.api.types.is_numeric_dtype(prepared["rating"]):
		raise ValueError("A coluna 'rating' deve ser numérica após a limpeza.")
	if prepared["rating"].isna().any():
		raise ValueError("A coluna 'rating' ainda contém valores ausentes.")
	if not prepared["rating"].map(math.isfinite).all():
		raise ValueError("A coluna 'rating' contém valores não finitos.")
	if prepared["variety"].isna().any() or prepared["variety"].str.strip().eq("").any():
		raise ValueError("A coluna 'variety' ainda contém valores ausentes ou vazios.")

	logger.info(
		"Valores ausentes após a transformação: %s",
		missing_values_report(prepared).to_dict(),
	)
	summary = _adapt_summary(rating_stats_by_variety(prepared), len(prepared))
	markdown = _render_markdown(
		summary,
		input_rows,
		len(prepared),
		ratings_removed,
		varieties_filled,
	)

	output_directory.mkdir(parents=True, exist_ok=True)
	summary.to_csv(
		output_directory / "summary.csv",
		index=False,
		encoding="utf-8",
	)
	(output_directory / "summary.md").write_text(markdown, encoding="utf-8")
	logger.info("Resumo exportado para %s", output_directory)
	return summary


def main() -> None:
	parser = argparse.ArgumentParser(description="Gera o resumo ETL dos vinhos.")
	parser.add_argument(
		"--input",
		type=Path,
		default=DEFAULT_INPUT_PATH,
		help=f"CSV de entrada (padrão: {DEFAULT_INPUT_PATH})",
	)
	args = parser.parse_args()

	logging.basicConfig(level=logging.INFO, format="%(message)s")
	run_etl(args.input)


if __name__ == "__main__":
	main()
