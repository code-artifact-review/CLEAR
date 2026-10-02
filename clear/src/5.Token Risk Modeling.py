import json
import os
from collections import Counter
from math import log
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from clear.src.my_utils.helper import (
    linedp_projects,
)

DATA_ROOT = '../Data'
TOKEN_VECTORIZER = CountVectorizer(lowercase=False)
TOKENIZER = TOKEN_VECTORIZER.build_tokenizer()


def load_preprocessed_line_data(
        dataset_name: str,
        release: str,
) -> pd.DataFrame:

    input_path = (
        f'{DATA_ROOT}/{dataset_name}/preprocessed_data/'
        f'{release}.csv'
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f'Preprocessed data file not found: {input_path}'
        )

    line_dataframe = pd.read_csv(input_path, encoding='utf-8')

    required_columns = {'filename', 'code_line', 'line-label'}
    missing_columns = required_columns - set(line_dataframe.columns)
    if missing_columns:
        raise ValueError(
            'Missing required columns in preprocessed data: '
            f'{sorted(missing_columns)}'
        )

    if line_dataframe.empty:
        raise ValueError(
            f'Preprocessed data is empty for release {release}.'
        )

    line_dataframe = line_dataframe.copy()
    line_dataframe['filename'] = (
        line_dataframe['filename'].astype(str)
    )
    line_dataframe['code_line'] = (
        line_dataframe['code_line'].fillna('').astype(str)
    )
    line_dataframe['line-label'] = (
        pd.to_numeric(
            line_dataframe['line-label'],
            errors='raise',
        ).astype(int)
    )

    invalid_labels = set(
        line_dataframe['line-label'].unique()
    ) - {0, 1}
    if invalid_labels:
        raise ValueError(
            'Line-level labels must be binary values 0 or 1. '
            f'Invalid labels: {sorted(invalid_labels)}'
        )

    return line_dataframe


def extract_unique_tokens(code_line: str) -> set:

    return set(TOKENIZER(code_line))


def calculate_suspiciousness_token_scores(
        dataset_name: str,
        release: str,
) -> dict:

    line_dataframe = load_preprocessed_line_data(
        dataset_name,
        release,
    )
    if line_dataframe.empty:
        raise ValueError(
            f'No code lines remain for release {release}.'
        )

    output_path = (
        f'{DATA_ROOT}/{dataset_name}/token_scores/'
        f'{release}_suspiciousness_token_scores.json'
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    final_suspiciousness_scores = (
        calculate_SmoothedLogRiskRatio_token_score_components(
            line_dataframe
        )
    )

    final_suspiciousness_scores = dict(
        sorted(
            final_suspiciousness_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    with open(output_path, 'w', encoding='utf-8') as output_file:
        json.dump(
            final_suspiciousness_scores,
            output_file,
            indent=2,
            ensure_ascii=False,
        )

    print(
        f'[{dataset_name}][{release}] Saved '
        f'{len(final_suspiciousness_scores)} '
        f'suspiciousness token scores to {output_path}'
    )

    return final_suspiciousness_scores


def calculate_SmoothedLogRiskRatio_token_score_components(
        line_dataframe: pd.DataFrame,
) -> dict:
    """
    Compare the defect risk of lines containing a token with the defect risk
    of lines not containing the token.

    A 0.5 continuity correction is applied to both risks.
    """

    defective_line_count_by_token = Counter()
    clean_line_count_by_token = Counter()

    total_defective_lines = int(
        (line_dataframe['line-label'] == 1).sum()
    )
    total_clean_lines = int(
        (line_dataframe['line-label'] == 0).sum()
    )

    for line_label, code_line in zip(
            line_dataframe['line-label'],
            line_dataframe['code_line'],
    ):
        unique_tokens = extract_unique_tokens(code_line)

        if line_label == 1:
            defective_line_count_by_token.update(unique_tokens)
        else:
            clean_line_count_by_token.update(unique_tokens)

    vocabulary = (
            set(defective_line_count_by_token)
            | set(clean_line_count_by_token)
    )

    suspiciousness_scores = {}

    for token in vocabulary:
        a = defective_line_count_by_token[token]
        b = clean_line_count_by_token[token]
        c = total_defective_lines - a
        d = total_clean_lines - b

        defect_risk_with_token = (
                (a + 0.5) / (a + b + 1.0)
        )
        defect_risk_without_token = (
                (c + 0.5) / (c + d + 1.0)
        )

        raw_suspiciousness_score = log(
            defect_risk_with_token
            / defect_risk_without_token
        )
        suspiciousness_score = max(
            0.0,
            raw_suspiciousness_score,
        )

        suspiciousness_scores[token] = suspiciousness_score

    return suspiciousness_scores


if __name__ == '__main__':
    datasets_projects = {
        'linedp_dataset': linedp_projects,
    }

    for dataset_name, projects in datasets_projects.items():
        for project_name, releases in projects.items():
            for release in releases:
                calculate_suspiciousness_token_scores(
                    dataset_name=dataset_name,
                    release=release,
                )
