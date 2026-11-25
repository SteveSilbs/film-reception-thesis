# DMC Exploratory Plot Package v0.1.2

- Generated: `2026-09-30T14:30:33.213180+00:00`
- Source: `data\processed\dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet`
- Rows: **13,180**
- Columns: **248**
- Complete critic+audience rows: **13,180**

## Detected columns

| role               | detected_column           | detection_method                         | dtype          |
| ------------------ | ------------------------- | ---------------------------------------- | -------------- |
| critic_score       | critic_score              | exact_alias:critic_score                 | float64        |
| audience_score     | audience_score            | exact_alias:audience_score               | float64        |
| runtime_minutes    | runtime_minutes           | exact_alias:runtime_minutes              | float64        |
| release_year       | release_year              | exact_alias:release_year                 | Int64          |
| release_date       | release_date_theaters     | exact_alias:release_date_theaters        | datetime64[ns] |
| genre              | genres_raw                | exact_alias:genres_raw                   | object         |
| director           | imdb_director_ids         | fuzzy_score:13                           | object         |
| actor              | <external actor bridge>   | phase1a_imdb_person_links_principal_cast |                |
| writer             | imdb_writer_ids           | fuzzy_score:13                           | object         |
| production_company | production_company_names  | exact_alias:production_company_names     | object         |
| mpa_group          | mpa_rating_group_enriched | exact_alias:mpa_rating_group_enriched    | object         |
| mpa_raw            | mpa_rating_raw_enriched   | exact_alias:mpa_rating_raw_enriched      | object         |
| language           | original_language_raw     | exact_alias:original_language_raw        | object         |
| english_flag       | language_english          | fuzzy_score:10                           | bool           |
| release_pattern    | tmdb_release_pattern      | exact_alias:tmdb_release_pattern         | object         |
| documentary_flag   | genre_documentary         | fuzzy_score:2                            | bool           |
| distributor        | distributor               | exact_alias:distributor                  | object         |
| film_id            | film_id                   | exact_alias:film_id                      | object         |
| imdb_id            | imdb_id                   | exact_alias:imdb_id                      | object         |
| title              | title                     | exact_alias:title                        | object         |

The complete source-field classification is in `tables/field_taxonomy.csv`; automatic rating screens use only fields classified as `metadata` unless an explicit opt-in flag is supplied.

## Largest descriptive rating spreads

### Critic Score

| variable                                    | variable_type | score_spread_points | method                                                            |
| ------------------------------------------- | ------------- | ------------------- | ----------------------------------------------------------------- |
| genre_primary_rt                            | categorical   | 34.46               | max eligible category mean - min eligible category mean           |
| genres_raw                                  | categorical   | 33.52               | exploded genre: max eligible genre mean - min eligible genre mean |
| principal_cast_count                        | categorical   | 29.90               | max eligible category mean - min eligible category mean           |
| writer_count                                | categorical   | 29.15               | max eligible category mean - min eligible category mean           |
| original_language_raw                       | categorical   | 26.44               | max eligible category mean - min eligible category mean           |
| genre_documentary                           | categorical   | 25.85               | max eligible category mean - min eligible category mean           |
| principal_cast_share_with_prior_corpus_film | numeric       | 22.93               | max decile-bin mean - min decile-bin mean                         |
| principal_cast_prior_corpus_films_mean      | numeric       | 22.92               | max decile-bin mean - min decile-bin mean                         |
| genre_anime                                 | categorical   | 20.60               | max eligible category mean - min eligible category mean           |
| principal_cast_prior_corpus_films_max       | numeric       | 20.29               | max decile-bin mean - min decile-bin mean                         |
| mpa_rating_harmonized                       | categorical   | 20.28               | max eligible category mean - min eligible category mean           |
| mpa_rating_group_enriched                   | categorical   | 20.28               | max eligible category mean - min eligible category mean           |
| principal_cast_age_known_share              | numeric       | 20.25               | max decile-bin mean - min decile-bin mean                         |
| language_english                            | categorical   | 20.17               | max eligible category mean - min eligible category mean           |
| tmdb_release_pattern                        | categorical   | 20.03               | max eligible category mean - min eligible category mean           |

### Audience Score

| variable                               | variable_type | score_spread_points | method                                                            |
| -------------------------------------- | ------------- | ------------------- | ----------------------------------------------------------------- |
| genres_raw                             | categorical   | 36.87               | exploded genre: max eligible genre mean - min eligible genre mean |
| genre_primary_rt                       | categorical   | 30.35               | max eligible category mean - min eligible category mean           |
| genre_anime                            | categorical   | 22.42               | max eligible category mean - min eligible category mean           |
| original_language_raw                  | categorical   | 20.47               | max eligible category mean - min eligible category mean           |
| runtime_minutes_rt                     | numeric       | 19.39               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes                        | numeric       | 19.39               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes_primary                | numeric       | 18.92               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes_squared                | numeric       | 18.92               | max decile-bin mean - min decile-bin mean                         |
| genre_documentary                      | categorical   | 16.50               | max eligible category mean - min eligible category mean           |
| genre_horror                           | categorical   | 15.99               | max eligible category mean - min eligible category mean           |
| writer_count                           | categorical   | 15.90               | max eligible category mean - min eligible category mean           |
| genre_music                            | categorical   | 14.50               | max eligible category mean - min eligible category mean           |
| principal_cast_count                   | categorical   | 14.46               | max eligible category mean - min eligible category mean           |
| principal_cast_prior_corpus_films_mean | numeric       | 14.07               | max decile-bin mean - min decile-bin mean                         |
| tmdb_release_pattern                   | categorical   | 14.03               | max eligible category mean - min eligible category mean           |

### Average Rating

| variable                                    | variable_type | score_spread_points | method                                                            |
| ------------------------------------------- | ------------- | ------------------- | ----------------------------------------------------------------- |
| genres_raw                                  | categorical   | 32.95               | exploded genre: max eligible genre mean - min eligible genre mean |
| genre_primary_rt                            | categorical   | 31.37               | max eligible category mean - min eligible category mean           |
| writer_count                                | categorical   | 22.53               | max eligible category mean - min eligible category mean           |
| principal_cast_count                        | categorical   | 22.18               | max eligible category mean - min eligible category mean           |
| original_language_raw                       | categorical   | 21.94               | max eligible category mean - min eligible category mean           |
| genre_anime                                 | categorical   | 21.51               | max eligible category mean - min eligible category mean           |
| genre_documentary                           | categorical   | 21.18               | max eligible category mean - min eligible category mean           |
| principal_cast_prior_corpus_films_mean      | numeric       | 18.49               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes_rt                          | numeric       | 18.01               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes                             | numeric       | 18.01               | max decile-bin mean - min decile-bin mean                         |
| principal_cast_share_with_prior_corpus_film | numeric       | 17.90               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes_primary                     | numeric       | 17.53               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes_squared                     | numeric       | 17.53               | max decile-bin mean - min decile-bin mean                         |
| tmdb_release_pattern                        | categorical   | 17.03               | max eligible category mean - min eligible category mean           |
| principal_cast_prior_corpus_films_max       | numeric       | 16.39               | max decile-bin mean - min decile-bin mean                         |

## Entity coverage

| entity_type        | unique_entities | median_films | mean_films | p90_films | p99_films | max_films |
| ------------------ | --------------- | ------------ | ---------- | --------- | --------- | --------- |
| director           | 7454            | 1.00         | 1.97       | 4.00      | 12.00     | 42        |
| writer             | 15924           | 1.00         | 1.75       | 3.00      | 10.00     | 43        |
| production_company | 13687           | 1.00         | 2.92       | 5.00      | 27.00     | 531       |
| actor              | 52560           | 1.00         | 2.21       | 4.00      | 22.00     | 78        |

## Plot manifest

- Generated plots: **109**
- Skipped/error entries: **0**

| number | family                          | rating         | variable                                            | filename                                                                                                                    |
| ------ | ------------------------------- | -------------- | --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| 1      | overall_score_histogram         | critic_score   |                                                     | reports\dmc_exploratory_plots_v012\plots\001_overall_critic_score_histogram.png                                             |
| 2      | overall_score_histogram         | audience_score |                                                     | reports\dmc_exploratory_plots_v012\plots\002_overall_audience_score_histogram.png                                           |
| 3      | overall_score_histogram         | average_rating |                                                     | reports\dmc_exploratory_plots_v012\plots\003_overall_average_rating_histogram.png                                           |
| 4      | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\004_genre_Drama_critic_score_hist.png                                              |
| 5      | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\005_genre_Drama_audience_score_hist.png                                            |
| 6      | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\006_genre_Drama_average_rating_hist.png                                            |
| 7      | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\007_genre_Drama_critic_audience_overlay.png                                        |
| 8      | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\008_genre_Comedy_critic_score_hist.png                                             |
| 9      | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\009_genre_Comedy_audience_score_hist.png                                           |
| 10     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\010_genre_Comedy_average_rating_hist.png                                           |
| 11     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\011_genre_Comedy_critic_audience_overlay.png                                       |
| 12     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\012_genre_Mystery_thriller_critic_score_hist.png                                   |
| 13     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\013_genre_Mystery_thriller_audience_score_hist.png                                 |
| 14     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\014_genre_Mystery_thriller_average_rating_hist.png                                 |
| 15     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\015_genre_Mystery_thriller_critic_audience_overlay.png                             |
| 16     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\016_genre_Action_critic_score_hist.png                                             |
| 17     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\017_genre_Action_audience_score_hist.png                                           |
| 18     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\018_genre_Action_average_rating_hist.png                                           |
| 19     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\019_genre_Action_critic_audience_overlay.png                                       |
| 20     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\020_genre_Documentary_critic_score_hist.png                                        |
| 21     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\021_genre_Documentary_audience_score_hist.png                                      |
| 22     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\022_genre_Documentary_average_rating_hist.png                                      |
| 23     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\023_genre_Documentary_critic_audience_overlay.png                                  |
| 24     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\024_genre_Romance_critic_score_hist.png                                            |
| 25     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\025_genre_Romance_audience_score_hist.png                                          |
| 26     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\026_genre_Romance_average_rating_hist.png                                          |
| 27     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\027_genre_Romance_critic_audience_overlay.png                                      |
| 28     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\028_genre_Horror_critic_score_hist.png                                             |
| 29     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\029_genre_Horror_audience_score_hist.png                                           |
| 30     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\030_genre_Horror_average_rating_hist.png                                           |
| 31     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\031_genre_Horror_critic_audience_overlay.png                                       |
| 32     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\032_genre_Adventure_critic_score_hist.png                                          |
| 33     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\033_genre_Adventure_audience_score_hist.png                                        |
| 34     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\034_genre_Adventure_average_rating_hist.png                                        |
| 35     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\035_genre_Adventure_critic_audience_overlay.png                                    |
| 36     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\036_genre_Fantasy_critic_score_hist.png                                            |
| 37     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\037_genre_Fantasy_audience_score_hist.png                                          |
| 38     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\038_genre_Fantasy_average_rating_hist.png                                          |
| 39     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\039_genre_Fantasy_critic_audience_overlay.png                                      |
| 40     | genre_rating_histogram          | critic_score   | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\040_genre_Crime_critic_score_hist.png                                              |
| 41     | genre_rating_histogram          | audience_score | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\041_genre_Crime_audience_score_hist.png                                            |
| 42     | genre_rating_histogram          | average_rating | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\042_genre_Crime_average_rating_hist.png                                            |
| 43     | genre_critic_audience_overlay   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\043_genre_Crime_critic_audience_overlay.png                                        |
| 44     | runtime_scatter                 | critic_score   | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\044_runtime_vs_critic_score_scatter.png                                            |
| 45     | runtime_scatter                 | audience_score | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\045_runtime_vs_audience_score_scatter.png                                          |
| 46     | runtime_scatter                 | average_rating | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\046_runtime_vs_average_rating_scatter.png                                          |
| 47     | runtime_binned                  | critic_score   | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\047_runtime_binned_critic_score.png                                                |
| 48     | runtime_binned                  | audience_score | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\048_runtime_binned_audience_score.png                                              |
| 49     | runtime_binned                  | average_rating | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\049_runtime_binned_average_rating.png                                              |
| 50     | entity_film_count_histogram     |                | imdb_director_ids                                   | reports\dmc_exploratory_plots_v012\plots\050_director_film_count_histogram.png                                              |
| 51     | entity_film_count_histogram_log |                | imdb_director_ids                                   | reports\dmc_exploratory_plots_v012\plots\051_director_film_count_histogram_log.png                                          |
| 52     | entity_film_count_histogram     |                | imdb_writer_ids                                     | reports\dmc_exploratory_plots_v012\plots\052_writer_film_count_histogram.png                                                |
| 53     | entity_film_count_histogram_log |                | imdb_writer_ids                                     | reports\dmc_exploratory_plots_v012\plots\053_writer_film_count_histogram_log.png                                            |
| 54     | entity_film_count_histogram     |                | production_company_names                            | reports\dmc_exploratory_plots_v012\plots\054_production_company_film_count_histogram.png                                    |
| 55     | entity_film_count_histogram_log |                | production_company_names                            | reports\dmc_exploratory_plots_v012\plots\055_production_company_film_count_histogram_log.png                                |
| 56     | entity_film_count_histogram     |                | data\processed\phase1a_imdb_person_links_v01.csv.gz | reports\dmc_exploratory_plots_v012\plots\056_actor_film_count_histogram.png                                                 |
| 57     | entity_film_count_histogram_log |                | data\processed\phase1a_imdb_person_links_v01.csv.gz | reports\dmc_exploratory_plots_v012\plots\057_actor_film_count_histogram_log.png                                             |
| 58     | auto_numeric_vs_rating          | critic_score   | principal_cast_share_with_prior_corpus_film         | reports\dmc_exploratory_plots_v012\plots\058_auto_numeric_principal_cast_share_with_prior_corpus_film_vs_critic_score.png   |
| 59     | auto_numeric_vs_rating          | critic_score   | principal_cast_prior_corpus_films_mean              | reports\dmc_exploratory_plots_v012\plots\059_auto_numeric_principal_cast_prior_corpus_films_mean_vs_critic_score.png        |
| 60     | auto_numeric_vs_rating          | critic_score   | principal_cast_prior_corpus_films_max               | reports\dmc_exploratory_plots_v012\plots\060_auto_numeric_principal_cast_prior_corpus_films_max_vs_critic_score.png         |
| 61     | auto_numeric_vs_rating          | critic_score   | principal_cast_age_known_share                      | reports\dmc_exploratory_plots_v012\plots\061_auto_numeric_principal_cast_age_known_share_vs_critic_score.png                |
| 62     | auto_numeric_vs_rating          | critic_score   | writer_count                                        | reports\dmc_exploratory_plots_v012\plots\062_auto_numeric_writer_count_vs_critic_score.png                                  |
| 63     | auto_numeric_vs_rating          | audience_score | runtime_minutes_primary                             | reports\dmc_exploratory_plots_v012\plots\063_auto_numeric_runtime_minutes_primary_vs_audience_score.png                     |
| 64     | auto_numeric_vs_rating          | audience_score | runtime_minutes_squared                             | reports\dmc_exploratory_plots_v012\plots\064_auto_numeric_runtime_minutes_squared_vs_audience_score.png                     |
| 65     | auto_numeric_vs_rating          | audience_score | runtime_minutes_rt                                  | reports\dmc_exploratory_plots_v012\plots\065_auto_numeric_runtime_minutes_rt_vs_audience_score.png                          |
| 66     | auto_numeric_vs_rating          | audience_score | runtime_minutes                                     | reports\dmc_exploratory_plots_v012\plots\066_auto_numeric_runtime_minutes_vs_audience_score.png                             |
| 67     | auto_numeric_vs_rating          | audience_score | principal_cast_prior_corpus_films_mean              | reports\dmc_exploratory_plots_v012\plots\067_auto_numeric_principal_cast_prior_corpus_films_mean_vs_audience_score.png      |
| 68     | auto_numeric_vs_rating          | average_rating | principal_cast_share_with_prior_corpus_film         | reports\dmc_exploratory_plots_v012\plots\068_auto_numeric_principal_cast_share_with_prior_corpus_film_vs_average_rating.png |
| 69     | auto_numeric_vs_rating          | average_rating | principal_cast_prior_corpus_films_mean              | reports\dmc_exploratory_plots_v012\plots\069_auto_numeric_principal_cast_prior_corpus_films_mean_vs_average_rating.png      |
| 70     | auto_numeric_vs_rating          | average_rating | principal_cast_prior_corpus_films_max               | reports\dmc_exploratory_plots_v012\plots\070_auto_numeric_principal_cast_prior_corpus_films_max_vs_average_rating.png       |
| 71     | auto_numeric_vs_rating          | average_rating | runtime_minutes_primary                             | reports\dmc_exploratory_plots_v012\plots\071_auto_numeric_runtime_minutes_primary_vs_average_rating.png                     |
| 72     | auto_numeric_vs_rating          | average_rating | runtime_minutes_squared                             | reports\dmc_exploratory_plots_v012\plots\072_auto_numeric_runtime_minutes_squared_vs_average_rating.png                     |
| 73     | auto_categorical_mean           | critic_score   | genre_primary_rt                                    | reports\dmc_exploratory_plots_v012\plots\073_auto_categorical_genre_primary_rt_vs_critic_score_mean.png                     |
| 74     | auto_categorical_boxplot        | critic_score   | genre_primary_rt                                    | reports\dmc_exploratory_plots_v012\plots\074_auto_categorical_critic_score_by_genre_primary_rt_boxplot.png                  |
| 75     | auto_categorical_mean           | critic_score   | genre_documentary                                   | reports\dmc_exploratory_plots_v012\plots\075_auto_categorical_genre_documentary_vs_critic_score_mean.png                    |
| 76     | auto_categorical_boxplot        | critic_score   | genre_documentary                                   | reports\dmc_exploratory_plots_v012\plots\076_auto_categorical_critic_score_by_genre_documentary_boxplot.png                 |
| 77     | auto_categorical_mean           | critic_score   | mpa_rating_harmonized                               | reports\dmc_exploratory_plots_v012\plots\077_auto_categorical_mpa_rating_harmonized_vs_critic_score_mean.png                |
| 78     | auto_categorical_boxplot        | critic_score   | mpa_rating_harmonized                               | reports\dmc_exploratory_plots_v012\plots\078_auto_categorical_critic_score_by_mpa_rating_harmonized_boxplot.png             |
| 79     | auto_categorical_mean           | critic_score   | language_english                                    | reports\dmc_exploratory_plots_v012\plots\079_auto_categorical_language_english_vs_critic_score_mean.png                     |
| 80     | auto_categorical_boxplot        | critic_score   | language_english                                    | reports\dmc_exploratory_plots_v012\plots\080_auto_categorical_critic_score_by_language_english_boxplot.png                  |
| 81     | auto_categorical_mean           | audience_score | genre_primary_rt                                    | reports\dmc_exploratory_plots_v012\plots\081_auto_categorical_genre_primary_rt_vs_audience_score_mean.png                   |
| 82     | auto_categorical_boxplot        | audience_score | genre_primary_rt                                    | reports\dmc_exploratory_plots_v012\plots\082_auto_categorical_audience_score_by_genre_primary_rt_boxplot.png                |
| 83     | auto_categorical_mean           | audience_score | genre_documentary                                   | reports\dmc_exploratory_plots_v012\plots\083_auto_categorical_genre_documentary_vs_audience_score_mean.png                  |
| 84     | auto_categorical_boxplot        | audience_score | genre_documentary                                   | reports\dmc_exploratory_plots_v012\plots\084_auto_categorical_audience_score_by_genre_documentary_boxplot.png               |
| 85     | auto_categorical_mean           | audience_score | genre_horror                                        | reports\dmc_exploratory_plots_v012\plots\085_auto_categorical_genre_horror_vs_audience_score_mean.png                       |
| 86     | auto_categorical_boxplot        | audience_score | genre_horror                                        | reports\dmc_exploratory_plots_v012\plots\086_auto_categorical_audience_score_by_genre_horror_boxplot.png                    |
| 87     | auto_categorical_mean           | audience_score | genre_mystery_thriller                              | reports\dmc_exploratory_plots_v012\plots\087_auto_categorical_genre_mystery_thriller_vs_audience_score_mean.png             |
| 88     | auto_categorical_boxplot        | audience_score | genre_mystery_thriller                              | reports\dmc_exploratory_plots_v012\plots\088_auto_categorical_audience_score_by_genre_mystery_thriller_boxplot.png          |
| 89     | auto_categorical_mean           | average_rating | genre_primary_rt                                    | reports\dmc_exploratory_plots_v012\plots\089_auto_categorical_genre_primary_rt_vs_average_rating_mean.png                   |
| 90     | auto_categorical_boxplot        | average_rating | genre_primary_rt                                    | reports\dmc_exploratory_plots_v012\plots\090_auto_categorical_average_rating_by_genre_primary_rt_boxplot.png                |
| 91     | auto_categorical_mean           | average_rating | genre_documentary                                   | reports\dmc_exploratory_plots_v012\plots\091_auto_categorical_genre_documentary_vs_average_rating_mean.png                  |
| 92     | auto_categorical_boxplot        | average_rating | genre_documentary                                   | reports\dmc_exploratory_plots_v012\plots\092_auto_categorical_average_rating_by_genre_documentary_boxplot.png               |
| 93     | auto_categorical_mean           | average_rating | language_english                                    | reports\dmc_exploratory_plots_v012\plots\093_auto_categorical_language_english_vs_average_rating_mean.png                   |
| 94     | auto_categorical_boxplot        | average_rating | language_english                                    | reports\dmc_exploratory_plots_v012\plots\094_auto_categorical_average_rating_by_language_english_boxplot.png                |
| 95     | auto_categorical_mean           | average_rating | original_language_raw                               | reports\dmc_exploratory_plots_v012\plots\095_auto_categorical_original_language_raw_vs_average_rating_mean.png              |
| 96     | auto_categorical_boxplot        | average_rating | original_language_raw                               | reports\dmc_exploratory_plots_v012\plots\096_auto_categorical_average_rating_by_original_language_raw_boxplot.png           |
| 110    | variable_spread_ranking         | critic_score   |                                                     | reports\dmc_exploratory_plots_v012\plots\110_variable_spread_ranking_critic_score.png                                       |
| 111    | variable_spread_ranking         | audience_score |                                                     | reports\dmc_exploratory_plots_v012\plots\111_variable_spread_ranking_audience_score.png                                     |
| 112    | variable_spread_ranking         | average_rating |                                                     | reports\dmc_exploratory_plots_v012\plots\112_variable_spread_ranking_average_rating.png                                     |
| 113    | mpa_mean_rating                 | critic_score   | mpa_rating_group_enriched                           | reports\dmc_exploratory_plots_v012\plots\113_mpa_vs_critic_score_mean.png                                                   |
| 114    | mpa_rating_boxplot              | critic_score   | mpa_rating_group_enriched                           | reports\dmc_exploratory_plots_v012\plots\114_critic_score_by_mpa_boxplot.png                                                |
| 115    | mpa_mean_rating                 | audience_score | mpa_rating_group_enriched                           | reports\dmc_exploratory_plots_v012\plots\115_mpa_vs_audience_score_mean.png                                                 |
| 116    | mpa_rating_boxplot              | audience_score | mpa_rating_group_enriched                           | reports\dmc_exploratory_plots_v012\plots\116_audience_score_by_mpa_boxplot.png                                              |
| 117    | mpa_mean_rating                 | average_rating | mpa_rating_group_enriched                           | reports\dmc_exploratory_plots_v012\plots\117_mpa_vs_average_rating_mean.png                                                 |
| 118    | mpa_rating_boxplot              | average_rating | mpa_rating_group_enriched                           | reports\dmc_exploratory_plots_v012\plots\118_average_rating_by_mpa_boxplot.png                                              |
| 119    | mpa_genre_heatmap               | critic_score   | mpa_rating_group_enriched × genres_raw              | reports\dmc_exploratory_plots_v012\plots\119_mpa_genre_heatmap_critic_score.png                                             |
| 120    | mpa_genre_heatmap               | audience_score | mpa_rating_group_enriched × genres_raw              | reports\dmc_exploratory_plots_v012\plots\120_mpa_genre_heatmap_audience_score.png                                           |
| 121    | mpa_genre_heatmap               | average_rating | mpa_rating_group_enriched × genres_raw              | reports\dmc_exploratory_plots_v012\plots\121_mpa_genre_heatmap_average_rating.png                                           |
| 122    | genre_critic_audience_scatter   |                | genres_raw                                          | reports\dmc_exploratory_plots_v012\plots\122_genre_mean_critic_vs_audience.png                                              |

## Interpretation cautions

- These outputs are descriptive exploratory analyses. Association does not imply causation.
- Categorical spread = range of eligible category means; numeric spread = range of decile-bin means.
- Minimum group/cell sizes suppress unstable tiny categories; inspect the supporting CSV tables before interpreting extremes.
- Multi-label genre/person/company fields are exploded, so their counts are film-entity or film-genre assignments.
- The v0.1.2 automatic substantive screens admit only fields classified as metadata.
- Outcome-derived, reconstructed reception, MPA audit/provenance, identifiers, post-release, and unknown fields are quarantined from automatic ranking.
- `tables/automatic_plot_fields.csv` distinguishes fields eligible for statistical ranking from fields eligible for the generic automatic plotter.
- Raw multi-label genre remains eligible only through the dedicated exploded-genre ranking path; canonical MPA is plotted only in the dedicated MPA block.
