from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache


class TokenNormalizer:
    def __init__(self, token_counts: Counter[str]) -> None:
        self.token_counts = token_counts
        self.surface_vocabulary = set(token_counts)
        self.canonical_surface = self._build_canonical_surface(token_counts)
        self.length_index = self._build_length_index(self.canonical_surface)

    def normalize_tokens(self, tokens: list[str]) -> list[str]:
        return [self.normalize_token(token) for token in tokens]

    def normalize_token(self, token: str) -> str:
        if token in self.surface_vocabulary:
            return token

        lowered = token.lower()
        if lowered in self.canonical_surface:
            return self.canonical_surface[lowered]

        if not token.isalpha() or len(token) < 4:
            return token

        match = self._find_typo_match(lowered)
        if match is None:
            return token
        return self.canonical_surface[match]

    @staticmethod
    def _build_canonical_surface(token_counts: Counter[str]) -> dict[str, str]:
        grouped_counts: dict[str, Counter[str]] = defaultdict(Counter)
        for token, count in token_counts.items():
            grouped_counts[token.lower()][token] += count
        return {
            lowered_token: surface_counts.most_common(1)[0][0]
            for lowered_token, surface_counts in grouped_counts.items()
        }

    @staticmethod
    def _build_length_index(canonical_surface: dict[str, str]) -> dict[int, list[str]]:
        length_index: dict[int, list[str]] = defaultdict(list)
        for lowered_token in canonical_surface:
            length_index[len(lowered_token)].append(lowered_token)
        return dict(length_index)

    @lru_cache(maxsize=20_000)
    def _find_typo_match(self, token: str) -> str | None:
        max_distance = 1 if len(token) <= 6 else 2
        candidate_lengths = range(max(1, len(token) - max_distance), len(token) + max_distance + 1)
        best_match: str | None = None
        best_distance = max_distance + 1
        best_frequency = -1

        for candidate_length in candidate_lengths:
            for candidate in self.length_index.get(candidate_length, []):
                if abs(len(candidate) - len(token)) > max_distance:
                    continue
                if candidate[0] != token[0]:
                    continue
                distance = damerau_levenshtein_distance(token, candidate, max_distance)
                if distance > max_distance:
                    continue
                frequency = self.token_counts[self.canonical_surface[candidate]]
                if distance < best_distance or (distance == best_distance and frequency > best_frequency):
                    best_match = candidate
                    best_distance = distance
                    best_frequency = frequency

        return best_match


def damerau_levenshtein_distance(source: str, target: str, max_distance: int) -> int:
    if source == target:
        return 0
    if abs(len(source) - len(target)) > max_distance:
        return max_distance + 1

    previous_row = list(range(len(target) + 1))
    previous_previous_row: list[int] | None = None

    for source_index, source_character in enumerate(source, start=1):
        current_row = [source_index]
        row_minimum = current_row[0]

        for target_index, target_character in enumerate(target, start=1):
            insertion = current_row[target_index - 1] + 1
            deletion = previous_row[target_index] + 1
            substitution = previous_row[target_index - 1] + (source_character != target_character)
            value = min(insertion, deletion, substitution)

            if (
                previous_previous_row is not None
                and source_index > 1
                and target_index > 1
                and source[source_index - 1] == target[target_index - 2]
                and source[source_index - 2] == target[target_index - 1]
            ):
                value = min(value, previous_previous_row[target_index - 2] + 1)

            current_row.append(value)
            row_minimum = min(row_minimum, value)

        if row_minimum > max_distance:
            return max_distance + 1

        previous_previous_row = previous_row
        previous_row = current_row

    return previous_row[-1]
