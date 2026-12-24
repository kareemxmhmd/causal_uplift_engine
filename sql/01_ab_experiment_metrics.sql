WITH group_stats AS (
    SELECT
        segment,
        COUNT(*) AS n_users,
        SUM(visit) AS total_visits,
        SUM(conversion) AS total_conversions,
        ROUND(AVG(visit), 5) AS visit_rate,
        ROUND(AVG(conversion), 5) AS conversion_rate,
        ROUND(SUM(conversion)::DOUBLE / NULLIF(SUM(visit), 0), 5) AS visit_to_conv_rate,
        ROUND(AVG(spend), 4) AS avg_spend_per_user,
        ROUND(AVG(spend) FILTER (WHERE conversion = 1), 2) AS avg_order_value,
        ROUND(STDDEV_SAMP(spend), 4) AS spend_std,
        ROUND(SUM(spend), 2) AS total_revenue
    FROM read_csv_auto('data/hillstrom.csv', header=true)
    GROUP BY segment
),
control AS (
    SELECT * FROM group_stats WHERE segment = 'No E-Mail'
)
SELECT
    g.segment,
    g.n_users,
    g.visit_rate,
    ROUND((g.visit_rate - c.visit_rate) * 100, 3) AS visit_lift_pp,
    g.conversion_rate,
    ROUND((g.conversion_rate - c.conversion_rate) * 100, 3) AS conv_lift_pp,
    g.avg_spend_per_user,
    ROUND(g.avg_spend_per_user - c.avg_spend_per_user, 4) AS incremental_spend_per_user,
    ROUND(100.0 * (g.avg_spend_per_user - c.avg_spend_per_user) / NULLIF(c.avg_spend_per_user, 0), 2) AS spend_lift_pct,
    g.avg_order_value,
    g.total_revenue
FROM group_stats g
CROSS JOIN control c
ORDER BY g.avg_spend_per_user DESC;
