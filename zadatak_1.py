import pandas as pd
from pathlib import Path


def vadjenje_top_20_posto_naslova(person_name, databases_dir):
    name_basics = pd.read_csv(
        databases_dir / "name.basics.tsv.gz",
        sep="\t",
        usecols=['nconst', 'primaryName']
    )

    person_ids = name_basics.loc[
        name_basics['primaryName'] == person_name,
        'nconst'
    ]

    if person_ids.empty:
        raise ValueError(f"Nije pronađena osoba sa imenom: {person_name}")

    if len(person_ids) > 1:
        raise ValueError(f"Pronađeno je više osoba sa imenom: {person_name}")

    person_id = person_ids.iloc[0]

    title_principals = pd.read_csv(
        databases_dir / "title.principals.tsv.gz",
        sep="\t",
        usecols=['tconst', 'nconst', 'category']
    )

    person_titles = title_principals.loc[
        (title_principals['nconst'] == person_id) &
        (title_principals['category'].isin(['actor', 'director'])),
        'tconst'
    ]

    person_title_ids = set(person_titles)

    title_basics = pd.read_csv(
        databases_dir / "title.basics.tsv.gz",
        sep="\t",
        usecols=['tconst', 'titleType', 'primaryTitle']
    )

    person_movies = title_basics.loc[
        (title_basics['tconst'].isin(person_title_ids)) &
        (title_basics['titleType'].isin(['movie', 'tvMovie'])),
        ['tconst', 'primaryTitle']
    ]

    title_ratings = pd.read_csv(
        databases_dir / "title.ratings.tsv.gz",
        sep="\t",
        usecols=['tconst', 'averageRating']
    )

    rated_movies = person_movies.merge(title_ratings, on="tconst", how="inner")

    if rated_movies.empty:
        return rated_movies[['averageRating', 'primaryTitle']]

    number_of_top_movies = max(1, int(len(rated_movies) * 0.2))

    top_movies = (
        rated_movies
        .sort_values(by="averageRating", ascending=False)
        .head(number_of_top_movies)
        [['averageRating', 'primaryTitle']]
    )

    return top_movies


if __name__ == "__main__":
    root = Path(__file__).parent.resolve()
    databases_dir = root / "imdb_baze"

    person = "Keanu Reeves"

    result = vadjenje_top_20_posto_naslova(person, databases_dir)

    print(f"Top 20% najbolje ocenjenih filmova za osobu {person}:\n")
    print(result.to_string(index=False))