SELECT
    recency,
    LN(1.0 + history) AS log_history,
    history AS raw_history,
    ROUND(history / GREATEST(13 - recency, 1), 4) AS spend_velocity,
    mens AS bought_mens_past,
    womens AS bought_womens_past,
    CASE WHEN mens = 1 AND womens = 1 THEN 1 ELSE 0 END AS bought_both_categories,
    newbie AS is_newbie,
    CASE WHEN channel = 'Web' THEN 1 ELSE 0 END AS channel_web,
    CASE WHEN channel = 'Phone' THEN 1 ELSE 0 END AS channel_phone,
    CASE WHEN channel = 'Multichannel' THEN 1 ELSE 0 END AS channel_multichannel,
    CASE WHEN zip_code = 'Urban' THEN 1 ELSE 0 END AS zip_urban,
    CASE WHEN zip_code = 'Suburban' THEN 1 ELSE 0 END AS zip_suburban,
    CASE WHEN zip_code = 'Rural' THEN 1 ELSE 0 END AS zip_rural,
    CAST(LEFT(history_segment, 1) AS INT) AS history_tier,
    segment AS segment_label,
    CASE
        WHEN segment = 'No E-Mail' THEN 0
        WHEN segment = 'Mens E-Mail' THEN 1
        WHEN segment = 'Womens E-Mail' THEN 2
    END AS treatment_arm,
    visit AS target_visit,
    conversion AS target_conversion,
    spend AS target_spend
FROM read_csv_auto('data/hillstrom.csv', header=true);
