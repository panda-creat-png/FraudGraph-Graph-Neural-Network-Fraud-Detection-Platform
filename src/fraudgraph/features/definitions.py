"""Feature definitions and schema for tabular and graph models."""

from typing import List

FEATURE_NAMES: List[str] = [
    # Transaction attributes
    "amount",
    "log_amount",
    "hour_of_day",
    "is_weekend",
    "channel_mobile",
    "channel_web",
    "channel_wire",
    "channel_pos",
    # Sender temporal graph metrics
    "sender_tx_count_1h",
    "sender_amount_sum_1h",
    "sender_tx_count_24h",
    "sender_amount_sum_24h",
    "sender_tx_count_7d",
    "sender_amount_sum_7d",
    "sender_out_degree_7d",
    "sender_in_degree_7d",
    "sender_degree_ratio",
    "sender_concentration_hhi",
    "sender_device_shared_count",
    "sender_ip_shared_count",
    "sender_ego_density",
    # Receiver temporal graph metrics
    "receiver_tx_count_24h",
    "receiver_amount_sum_24h",
    "receiver_in_degree_7d",
    "receiver_out_degree_7d",
    "receiver_concentration_hhi",
    # Pairwise / Structural features
    "is_new_counterparty",
    "has_reciprocal_edge",
    "has_3_cycle",
    "amount_to_avg_ratio_sender"
]
