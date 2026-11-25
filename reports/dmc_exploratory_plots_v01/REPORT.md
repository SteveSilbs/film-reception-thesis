# DMC Exploratory Plot Package v0.1

- Generated: `2026-09-30T00:10:31.492706+00:00`
- Source: `data\processed\dmc_us_theatrical_master_1970_2023-04-12_v03_mpa_final.parquet`
- Rows: **13,180**
- Columns: **248**
- Complete critic+audience rows: **13,180**

## Detected columns

| role               | detected_column           | detection_method                      | dtype          |
| ------------------ | ------------------------- | ------------------------------------- | -------------- |
| critic_score       | critic_score              | exact_alias:critic_score              | float64        |
| audience_score     | audience_score            | exact_alias:audience_score            | float64        |
| runtime_minutes    | runtime_minutes           | exact_alias:runtime_minutes           | float64        |
| release_year       | release_year              | exact_alias:release_year              | Int64          |
| release_date       | release_date_theaters     | exact_alias:release_date_theaters     | datetime64[ns] |
| genre              | genres_raw                | exact_alias:genres_raw                | object         |
| director           | imdb_director_ids         | fuzzy_score:13                        | object         |
| writer             | imdb_writer_ids           | fuzzy_score:13                        | object         |
| production_company | production_company_names  | exact_alias:production_company_names  | object         |
| mpa_group          | mpa_rating_group_enriched | exact_alias:mpa_rating_group_enriched | object         |
| mpa_raw            | mpa_rating_raw_enriched   | exact_alias:mpa_rating_raw_enriched   | object         |
| language           | original_language_raw     | exact_alias:original_language_raw     | object         |
| english_flag       | language_english          | fuzzy_score:10                        | bool           |
| release_pattern    | tmdb_release_pattern      | exact_alias:tmdb_release_pattern      | object         |
| documentary_flag   | genre_documentary         | fuzzy_score:2                         | bool           |
| distributor        | distributor               | exact_alias:distributor               | object         |
| imdb_id            | imdb_id                   | exact_alias:imdb_id                   | object         |
| title              | title                     | exact_alias:title                     | object         |

## Largest descriptive rating spreads

### Critic Score

| variable                                   | variable_type | score_spread_points | method                                                            |
| ------------------------------------------ | ------------- | ------------------- | ----------------------------------------------------------------- |
| archived_tomatometer_reconstructed         | numeric       | 87.05               | max decile-bin mean - min decile-bin mean                         |
| archived_tomatometer_reconstructed_rounded | numeric       | 86.78               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_share_wilson95_low          | numeric       | 84.21               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_share_wilson95_high         | numeric       | 82.97               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_critic_review_count         | numeric       | 63.51               | max decile-bin mean - min decile-bin mean                         |
| archived_rotten_critic_review_count        | numeric       | 55.08               | max decile-bin mean - min decile-bin mean                         |
| polarity_class                             | categorical   | 53.37               | max eligible category mean - min eligible category mean           |
| gap_direction_t15                          | categorical   | 49.79               | max eligible category mean - min eligible category mean           |
| gap_direction_class                        | categorical   | 45.92               | max eligible category mean - min eligible category mean           |
| gap_direction_t10                          | categorical   | 45.92               | max eligible category mean - min eligible category mean           |
| gap_direction_t5                           | categorical   | 41.32               | max eligible category mean - min eligible category mean           |
| genre_primary_rt                           | categorical   | 34.46               | max eligible category mean - min eligible category mean           |
| archived_fresh_share_wilson95_width_pp     | numeric       | 34.29               | max decile-bin mean - min decile-bin mean                         |
| genres_raw                                 | categorical   | 33.52               | exploded genre: max eligible genre mean - min eligible genre mean |
| principal_cast_count                       | categorical   | 29.90               | max eligible category mean - min eligible category mean           |

### Audience Score

| variable                                   | variable_type | score_spread_points | method                                                            |
| ------------------------------------------ | ------------- | ------------------- | ----------------------------------------------------------------- |
| archived_tomatometer_reconstructed         | numeric       | 41.79               | max decile-bin mean - min decile-bin mean                         |
| archived_tomatometer_reconstructed_rounded | numeric       | 41.68               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_share_wilson95_low          | numeric       | 41.50               | max decile-bin mean - min decile-bin mean                         |
| polarity_class                             | categorical   | 38.99               | max eligible category mean - min eligible category mean           |
| archived_fresh_share_wilson95_high         | numeric       | 38.96               | max decile-bin mean - min decile-bin mean                         |
| genres_raw                                 | categorical   | 36.87               | exploded genre: max eligible genre mean - min eligible genre mean |
| archived_fresh_critic_review_count         | numeric       | 32.23               | max decile-bin mean - min decile-bin mean                         |
| genre_primary_rt                           | categorical   | 30.35               | max eligible category mean - min eligible category mean           |
| archived_rotten_critic_review_count        | numeric       | 23.02               | max decile-bin mean - min decile-bin mean                         |
| genre_anime                                | categorical   | 22.42               | max eligible category mean - min eligible category mean           |
| archived_fresh_share_wilson95_width_pp     | numeric       | 20.74               | max decile-bin mean - min decile-bin mean                         |
| original_language_raw                      | categorical   | 20.47               | max eligible category mean - min eligible category mean           |
| runtime_minutes_rt                         | numeric       | 19.39               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes                            | numeric       | 19.39               | max decile-bin mean - min decile-bin mean                         |
| runtime_minutes_primary                    | numeric       | 18.92               | max decile-bin mean - min decile-bin mean                         |

### Average Rating

| variable                                   | variable_type | score_spread_points | method                                                            |
| ------------------------------------------ | ------------- | ------------------- | ----------------------------------------------------------------- |
| archived_tomatometer_reconstructed         | numeric       | 64.42               | max decile-bin mean - min decile-bin mean                         |
| archived_tomatometer_reconstructed_rounded | numeric       | 64.23               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_share_wilson95_low          | numeric       | 62.86               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_share_wilson95_high         | numeric       | 60.96               | max decile-bin mean - min decile-bin mean                         |
| archived_fresh_critic_review_count         | numeric       | 47.87               | max decile-bin mean - min decile-bin mean                         |
| polarity_class                             | categorical   | 46.18               | max eligible category mean - min eligible category mean           |
| archived_rotten_critic_review_count        | numeric       | 39.05               | max decile-bin mean - min decile-bin mean                         |
| genres_raw                                 | categorical   | 32.95               | exploded genre: max eligible genre mean - min eligible genre mean |
| genre_primary_rt                           | categorical   | 31.37               | max eligible category mean - min eligible category mean           |
| archived_fresh_share_wilson95_width_pp     | numeric       | 27.52               | max decile-bin mean - min decile-bin mean                         |
| writer_count                               | categorical   | 22.53               | max eligible category mean - min eligible category mean           |
| principal_cast_count                       | categorical   | 22.18               | max eligible category mean - min eligible category mean           |
| original_language_raw                      | categorical   | 21.94               | max eligible category mean - min eligible category mean           |
| genre_anime                                | categorical   | 21.51               | max eligible category mean - min eligible category mean           |
| genre_documentary                          | categorical   | 21.18               | max eligible category mean - min eligible category mean           |

## Entity coverage

| entity_type        | unique_entities | median_films | mean_films | p90_films | p99_films | max_films |
| ------------------ | --------------- | ------------ | ---------- | --------- | --------- | --------- |
| director           | 7454            | 1.00         | 1.97       | 4.00      | 12.00     | 42        |
| writer             | 15924           | 1.00         | 1.75       | 3.00      | 10.00     | 43        |
| production_company | 13687           | 1.00         | 2.92       | 5.00      | 27.00     | 531       |

## Plot manifest

- Generated plots: **122**
- Skipped/error entries: **0**

| number | family                          | rating         | variable                                   | filename                                                                                                                         |
| ------ | ------------------------------- | -------------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| 1      | overall_score_histogram         | critic_score   |                                            | reports\dmc_exploratory_plots_v01\plots\001_overall_critic_score_histogram.png                                                   |
| 2      | overall_score_histogram         | audience_score |                                            | reports\dmc_exploratory_plots_v01\plots\002_overall_audience_score_histogram.png                                                 |
| 3      | overall_score_histogram         | average_rating |                                            | reports\dmc_exploratory_plots_v01\plots\003_overall_average_rating_histogram.png                                                 |
| 4      | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\004_genre_Drama_critic_score_hist.png                                                    |
| 5      | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\005_genre_Drama_audience_score_hist.png                                                  |
| 6      | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\006_genre_Drama_average_rating_hist.png                                                  |
| 7      | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\007_genre_Drama_critic_audience_overlay.png                                              |
| 8      | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\008_genre_Comedy_critic_score_hist.png                                                   |
| 9      | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\009_genre_Comedy_audience_score_hist.png                                                 |
| 10     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\010_genre_Comedy_average_rating_hist.png                                                 |
| 11     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\011_genre_Comedy_critic_audience_overlay.png                                             |
| 12     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\012_genre_Mystery_thriller_critic_score_hist.png                                         |
| 13     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\013_genre_Mystery_thriller_audience_score_hist.png                                       |
| 14     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\014_genre_Mystery_thriller_average_rating_hist.png                                       |
| 15     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\015_genre_Mystery_thriller_critic_audience_overlay.png                                   |
| 16     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\016_genre_Action_critic_score_hist.png                                                   |
| 17     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\017_genre_Action_audience_score_hist.png                                                 |
| 18     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\018_genre_Action_average_rating_hist.png                                                 |
| 19     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\019_genre_Action_critic_audience_overlay.png                                             |
| 20     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\020_genre_Documentary_critic_score_hist.png                                              |
| 21     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\021_genre_Documentary_audience_score_hist.png                                            |
| 22     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\022_genre_Documentary_average_rating_hist.png                                            |
| 23     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\023_genre_Documentary_critic_audience_overlay.png                                        |
| 24     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\024_genre_Romance_critic_score_hist.png                                                  |
| 25     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\025_genre_Romance_audience_score_hist.png                                                |
| 26     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\026_genre_Romance_average_rating_hist.png                                                |
| 27     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\027_genre_Romance_critic_audience_overlay.png                                            |
| 28     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\028_genre_Horror_critic_score_hist.png                                                   |
| 29     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\029_genre_Horror_audience_score_hist.png                                                 |
| 30     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\030_genre_Horror_average_rating_hist.png                                                 |
| 31     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\031_genre_Horror_critic_audience_overlay.png                                             |
| 32     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\032_genre_Adventure_critic_score_hist.png                                                |
| 33     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\033_genre_Adventure_audience_score_hist.png                                              |
| 34     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\034_genre_Adventure_average_rating_hist.png                                              |
| 35     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\035_genre_Adventure_critic_audience_overlay.png                                          |
| 36     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\036_genre_Fantasy_critic_score_hist.png                                                  |
| 37     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\037_genre_Fantasy_audience_score_hist.png                                                |
| 38     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\038_genre_Fantasy_average_rating_hist.png                                                |
| 39     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\039_genre_Fantasy_critic_audience_overlay.png                                            |
| 40     | genre_rating_histogram          | critic_score   | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\040_genre_Crime_critic_score_hist.png                                                    |
| 41     | genre_rating_histogram          | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\041_genre_Crime_audience_score_hist.png                                                  |
| 42     | genre_rating_histogram          | average_rating | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\042_genre_Crime_average_rating_hist.png                                                  |
| 43     | genre_critic_audience_overlay   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\043_genre_Crime_critic_audience_overlay.png                                              |
| 44     | runtime_scatter                 | critic_score   | runtime_minutes                            | reports\dmc_exploratory_plots_v01\plots\044_runtime_vs_critic_score_scatter.png                                                  |
| 45     | runtime_scatter                 | audience_score | runtime_minutes                            | reports\dmc_exploratory_plots_v01\plots\045_runtime_vs_audience_score_scatter.png                                                |
| 46     | runtime_scatter                 | average_rating | runtime_minutes                            | reports\dmc_exploratory_plots_v01\plots\046_runtime_vs_average_rating_scatter.png                                                |
| 47     | runtime_binned                  | critic_score   | runtime_minutes                            | reports\dmc_exploratory_plots_v01\plots\047_runtime_binned_critic_score.png                                                      |
| 48     | runtime_binned                  | audience_score | runtime_minutes                            | reports\dmc_exploratory_plots_v01\plots\048_runtime_binned_audience_score.png                                                    |
| 49     | runtime_binned                  | average_rating | runtime_minutes                            | reports\dmc_exploratory_plots_v01\plots\049_runtime_binned_average_rating.png                                                    |
| 50     | entity_film_count_histogram     |                | imdb_director_ids                          | reports\dmc_exploratory_plots_v01\plots\050_director_film_count_histogram.png                                                    |
| 51     | entity_film_count_histogram_log |                | imdb_director_ids                          | reports\dmc_exploratory_plots_v01\plots\051_director_film_count_histogram_log.png                                                |
| 52     | entity_film_count_histogram     |                | imdb_writer_ids                            | reports\dmc_exploratory_plots_v01\plots\052_writer_film_count_histogram.png                                                      |
| 53     | entity_film_count_histogram_log |                | imdb_writer_ids                            | reports\dmc_exploratory_plots_v01\plots\053_writer_film_count_histogram_log.png                                                  |
| 54     | entity_film_count_histogram     |                | production_company_names                   | reports\dmc_exploratory_plots_v01\plots\054_production_company_film_count_histogram.png                                          |
| 55     | entity_film_count_histogram_log |                | production_company_names                   | reports\dmc_exploratory_plots_v01\plots\055_production_company_film_count_histogram_log.png                                      |
| 56     | auto_numeric_vs_rating          | critic_score   | archived_tomatometer_reconstructed_rounded | reports\dmc_exploratory_plots_v01\plots\056_auto_numeric_archived_tomatometer_reconstructed_rounded_vs_critic_score.png          |
| 57     | auto_numeric_vs_rating          | critic_score   | archived_tomatometer_reconstructed         | reports\dmc_exploratory_plots_v01\plots\057_auto_numeric_archived_tomatometer_reconstructed_vs_critic_score.png                  |
| 58     | auto_numeric_vs_rating          | critic_score   | archived_fresh_share_wilson95_high         | reports\dmc_exploratory_plots_v01\plots\058_auto_numeric_archived_fresh_share_wilson95_high_vs_critic_score.png                  |
| 59     | auto_numeric_vs_rating          | critic_score   | archived_fresh_share_wilson95_low          | reports\dmc_exploratory_plots_v01\plots\059_auto_numeric_archived_fresh_share_wilson95_low_vs_critic_score.png                   |
| 60     | auto_numeric_vs_rating          | critic_score   | archived_fresh_critic_review_count         | reports\dmc_exploratory_plots_v01\plots\060_auto_numeric_archived_fresh_critic_review_count_vs_critic_score.png                  |
| 61     | auto_numeric_vs_rating          | critic_score   | archived_rotten_critic_review_count        | reports\dmc_exploratory_plots_v01\plots\061_auto_numeric_archived_rotten_critic_review_count_vs_critic_score.png                 |
| 62     | auto_numeric_vs_rating          | audience_score | archived_tomatometer_reconstructed         | reports\dmc_exploratory_plots_v01\plots\062_auto_numeric_archived_tomatometer_reconstructed_vs_audience_score.png                |
| 63     | auto_numeric_vs_rating          | audience_score | archived_tomatometer_reconstructed_rounded | reports\dmc_exploratory_plots_v01\plots\063_auto_numeric_archived_tomatometer_reconstructed_rounded_vs_audience_score.png        |
| 64     | auto_numeric_vs_rating          | audience_score | archived_fresh_share_wilson95_low          | reports\dmc_exploratory_plots_v01\plots\064_auto_numeric_archived_fresh_share_wilson95_low_vs_audience_score.png                 |
| 65     | auto_numeric_vs_rating          | audience_score | archived_fresh_share_wilson95_high         | reports\dmc_exploratory_plots_v01\plots\065_auto_numeric_archived_fresh_share_wilson95_high_vs_audience_score.png                |
| 66     | auto_numeric_vs_rating          | audience_score | archived_fresh_critic_review_count         | reports\dmc_exploratory_plots_v01\plots\066_auto_numeric_archived_fresh_critic_review_count_vs_audience_score.png                |
| 67     | auto_numeric_vs_rating          | audience_score | archived_rotten_critic_review_count        | reports\dmc_exploratory_plots_v01\plots\067_auto_numeric_archived_rotten_critic_review_count_vs_audience_score.png               |
| 68     | auto_numeric_vs_rating          | average_rating | archived_tomatometer_reconstructed         | reports\dmc_exploratory_plots_v01\plots\068_auto_numeric_archived_tomatometer_reconstructed_vs_average_rating.png                |
| 69     | auto_numeric_vs_rating          | average_rating | archived_tomatometer_reconstructed_rounded | reports\dmc_exploratory_plots_v01\plots\069_auto_numeric_archived_tomatometer_reconstructed_rounded_vs_average_rating.png        |
| 70     | auto_numeric_vs_rating          | average_rating | archived_fresh_share_wilson95_low          | reports\dmc_exploratory_plots_v01\plots\070_auto_numeric_archived_fresh_share_wilson95_low_vs_average_rating.png                 |
| 71     | auto_numeric_vs_rating          | average_rating | archived_fresh_share_wilson95_high         | reports\dmc_exploratory_plots_v01\plots\071_auto_numeric_archived_fresh_share_wilson95_high_vs_average_rating.png                |
| 72     | auto_numeric_vs_rating          | average_rating | archived_fresh_critic_review_count         | reports\dmc_exploratory_plots_v01\plots\072_auto_numeric_archived_fresh_critic_review_count_vs_average_rating.png                |
| 73     | auto_numeric_vs_rating          | average_rating | archived_rotten_critic_review_count        | reports\dmc_exploratory_plots_v01\plots\073_auto_numeric_archived_rotten_critic_review_count_vs_average_rating.png               |
| 74     | auto_categorical_mean           | critic_score   | polarity_class                             | reports\dmc_exploratory_plots_v01\plots\074_auto_categorical_polarity_class_vs_critic_score_mean.png                             |
| 75     | auto_categorical_boxplot        | critic_score   | polarity_class                             | reports\dmc_exploratory_plots_v01\plots\075_auto_categorical_critic_score_by_polarity_class_boxplot.png                          |
| 76     | auto_categorical_mean           | critic_score   | gap_direction_t5                           | reports\dmc_exploratory_plots_v01\plots\076_auto_categorical_gap_direction_t5_vs_critic_score_mean.png                           |
| 77     | auto_categorical_boxplot        | critic_score   | gap_direction_t5                           | reports\dmc_exploratory_plots_v01\plots\077_auto_categorical_critic_score_by_gap_direction_t5_boxplot.png                        |
| 78     | auto_categorical_mean           | critic_score   | gap_direction_class                        | reports\dmc_exploratory_plots_v01\plots\078_auto_categorical_gap_direction_class_vs_critic_score_mean.png                        |
| 79     | auto_categorical_boxplot        | critic_score   | gap_direction_class                        | reports\dmc_exploratory_plots_v01\plots\079_auto_categorical_critic_score_by_gap_direction_class_boxplot.png                     |
| 80     | auto_categorical_mean           | critic_score   | gap_direction_t10                          | reports\dmc_exploratory_plots_v01\plots\080_auto_categorical_gap_direction_t10_vs_critic_score_mean.png                          |
| 81     | auto_categorical_boxplot        | critic_score   | gap_direction_t10                          | reports\dmc_exploratory_plots_v01\plots\081_auto_categorical_critic_score_by_gap_direction_t10_boxplot.png                       |
| 82     | auto_categorical_mean           | critic_score   | gap_direction_t15                          | reports\dmc_exploratory_plots_v01\plots\082_auto_categorical_gap_direction_t15_vs_critic_score_mean.png                          |
| 83     | auto_categorical_boxplot        | critic_score   | gap_direction_t15                          | reports\dmc_exploratory_plots_v01\plots\083_auto_categorical_critic_score_by_gap_direction_t15_boxplot.png                       |
| 84     | auto_categorical_mean           | critic_score   | genre_primary_rt                           | reports\dmc_exploratory_plots_v01\plots\084_auto_categorical_genre_primary_rt_vs_critic_score_mean.png                           |
| 85     | auto_categorical_boxplot        | critic_score   | genre_primary_rt                           | reports\dmc_exploratory_plots_v01\plots\085_auto_categorical_critic_score_by_genre_primary_rt_boxplot.png                        |
| 86     | auto_categorical_mean           | audience_score | polarity_class                             | reports\dmc_exploratory_plots_v01\plots\086_auto_categorical_polarity_class_vs_audience_score_mean.png                           |
| 87     | auto_categorical_boxplot        | audience_score | polarity_class                             | reports\dmc_exploratory_plots_v01\plots\087_auto_categorical_audience_score_by_polarity_class_boxplot.png                        |
| 88     | auto_categorical_mean           | audience_score | genre_primary_rt                           | reports\dmc_exploratory_plots_v01\plots\088_auto_categorical_genre_primary_rt_vs_audience_score_mean.png                         |
| 89     | auto_categorical_boxplot        | audience_score | genre_primary_rt                           | reports\dmc_exploratory_plots_v01\plots\089_auto_categorical_audience_score_by_genre_primary_rt_boxplot.png                      |
| 90     | auto_categorical_mean           | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\090_auto_categorical_genres_raw_vs_audience_score_mean.png                               |
| 91     | auto_categorical_boxplot        | audience_score | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\091_auto_categorical_audience_score_by_genres_raw_boxplot.png                            |
| 92     | auto_categorical_mean           | audience_score | genre_documentary                          | reports\dmc_exploratory_plots_v01\plots\092_auto_categorical_genre_documentary_vs_audience_score_mean.png                        |
| 93     | auto_categorical_boxplot        | audience_score | genre_documentary                          | reports\dmc_exploratory_plots_v01\plots\093_auto_categorical_audience_score_by_genre_documentary_boxplot.png                     |
| 94     | auto_categorical_mean           | audience_score | genre_horror                               | reports\dmc_exploratory_plots_v01\plots\094_auto_categorical_genre_horror_vs_audience_score_mean.png                             |
| 95     | auto_categorical_boxplot        | audience_score | genre_horror                               | reports\dmc_exploratory_plots_v01\plots\095_auto_categorical_audience_score_by_genre_horror_boxplot.png                          |
| 96     | auto_categorical_mean           | audience_score | mpa_nonmanual_override_original_value      | reports\dmc_exploratory_plots_v01\plots\096_auto_categorical_mpa_nonmanual_override_original_value_vs_audience_score_mean.png    |
| 97     | auto_categorical_boxplot        | audience_score | mpa_nonmanual_override_original_value      | reports\dmc_exploratory_plots_v01\plots\097_auto_categorical_audience_score_by_mpa_nonmanual_override_original_value_boxplot.png |
| 98     | auto_categorical_mean           | average_rating | polarity_class                             | reports\dmc_exploratory_plots_v01\plots\098_auto_categorical_polarity_class_vs_average_rating_mean.png                           |
| 99     | auto_categorical_boxplot        | average_rating | polarity_class                             | reports\dmc_exploratory_plots_v01\plots\099_auto_categorical_average_rating_by_polarity_class_boxplot.png                        |
| 100    | auto_categorical_mean           | average_rating | gap_direction_t5                           | reports\dmc_exploratory_plots_v01\plots\100_auto_categorical_gap_direction_t5_vs_average_rating_mean.png                         |
| 101    | auto_categorical_boxplot        | average_rating | gap_direction_t5                           | reports\dmc_exploratory_plots_v01\plots\101_auto_categorical_average_rating_by_gap_direction_t5_boxplot.png                      |
| 102    | auto_categorical_mean           | average_rating | gap_direction_class                        | reports\dmc_exploratory_plots_v01\plots\102_auto_categorical_gap_direction_class_vs_average_rating_mean.png                      |
| 103    | auto_categorical_boxplot        | average_rating | gap_direction_class                        | reports\dmc_exploratory_plots_v01\plots\103_auto_categorical_average_rating_by_gap_direction_class_boxplot.png                   |
| 104    | auto_categorical_mean           | average_rating | gap_direction_t10                          | reports\dmc_exploratory_plots_v01\plots\104_auto_categorical_gap_direction_t10_vs_average_rating_mean.png                        |
| 105    | auto_categorical_boxplot        | average_rating | gap_direction_t10                          | reports\dmc_exploratory_plots_v01\plots\105_auto_categorical_average_rating_by_gap_direction_t10_boxplot.png                     |
| 106    | auto_categorical_mean           | average_rating | gap_direction_t15                          | reports\dmc_exploratory_plots_v01\plots\106_auto_categorical_gap_direction_t15_vs_average_rating_mean.png                        |
| 107    | auto_categorical_boxplot        | average_rating | gap_direction_t15                          | reports\dmc_exploratory_plots_v01\plots\107_auto_categorical_average_rating_by_gap_direction_t15_boxplot.png                     |
| 108    | auto_categorical_mean           | average_rating | genre_primary_rt                           | reports\dmc_exploratory_plots_v01\plots\108_auto_categorical_genre_primary_rt_vs_average_rating_mean.png                         |
| 109    | auto_categorical_boxplot        | average_rating | genre_primary_rt                           | reports\dmc_exploratory_plots_v01\plots\109_auto_categorical_average_rating_by_genre_primary_rt_boxplot.png                      |
| 110    | variable_spread_ranking         | critic_score   |                                            | reports\dmc_exploratory_plots_v01\plots\110_variable_spread_ranking_critic_score.png                                             |
| 111    | variable_spread_ranking         | audience_score |                                            | reports\dmc_exploratory_plots_v01\plots\111_variable_spread_ranking_audience_score.png                                           |
| 112    | variable_spread_ranking         | average_rating |                                            | reports\dmc_exploratory_plots_v01\plots\112_variable_spread_ranking_average_rating.png                                           |
| 113    | mpa_mean_rating                 | critic_score   | mpa_rating_group_enriched                  | reports\dmc_exploratory_plots_v01\plots\113_mpa_vs_critic_score_mean.png                                                         |
| 114    | mpa_rating_boxplot              | critic_score   | mpa_rating_group_enriched                  | reports\dmc_exploratory_plots_v01\plots\114_critic_score_by_mpa_boxplot.png                                                      |
| 115    | mpa_mean_rating                 | audience_score | mpa_rating_group_enriched                  | reports\dmc_exploratory_plots_v01\plots\115_mpa_vs_audience_score_mean.png                                                       |
| 116    | mpa_rating_boxplot              | audience_score | mpa_rating_group_enriched                  | reports\dmc_exploratory_plots_v01\plots\116_audience_score_by_mpa_boxplot.png                                                    |
| 117    | mpa_mean_rating                 | average_rating | mpa_rating_group_enriched                  | reports\dmc_exploratory_plots_v01\plots\117_mpa_vs_average_rating_mean.png                                                       |
| 118    | mpa_rating_boxplot              | average_rating | mpa_rating_group_enriched                  | reports\dmc_exploratory_plots_v01\plots\118_average_rating_by_mpa_boxplot.png                                                    |
| 119    | mpa_genre_heatmap               | critic_score   | mpa_rating_group_enriched × genres_raw     | reports\dmc_exploratory_plots_v01\plots\119_mpa_genre_heatmap_critic_score.png                                                   |
| 120    | mpa_genre_heatmap               | audience_score | mpa_rating_group_enriched × genres_raw     | reports\dmc_exploratory_plots_v01\plots\120_mpa_genre_heatmap_audience_score.png                                                 |
| 121    | mpa_genre_heatmap               | average_rating | mpa_rating_group_enriched × genres_raw     | reports\dmc_exploratory_plots_v01\plots\121_mpa_genre_heatmap_average_rating.png                                                 |
| 122    | genre_critic_audience_scatter   |                | genres_raw                                 | reports\dmc_exploratory_plots_v01\plots\122_genre_mean_critic_vs_audience.png                                                    |

## Interpretation cautions

- These outputs are descriptive exploratory analyses. Association does not imply causation.
- Categorical spread = range of eligible category means; numeric spread = range of decile-bin means.
- Minimum group/cell sizes suppress unstable tiny categories; inspect the supporting CSV tables before interpreting extremes.
- Multi-label genre/person/company fields are exploded, so their counts are film-entity or film-genre assignments.
- Post-release variables may be useful descriptively but should not automatically be treated as valid pre-release predictors.
