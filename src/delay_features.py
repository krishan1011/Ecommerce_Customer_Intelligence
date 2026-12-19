"""Order-grain delivery-risk features with strictly time-safe seller/route history."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandera as pa
from pandera import Check, Column

from .config import DATA_PROCESSED, PARAMS
from .features import REGIONS, haversine_km

DELAY_PARAMS = PARAMS["delay"]
DELAY_DIR = DATA_PROCESSED / "delay"

ID_COLUMNS = ["order_id", "customer_unique_id", "purchase_ts", "split"]
TARGET_COLUMNS = ["label_late", "label_available_ts", "label_late_calendar_day"]
PROVENANCE_COLUMNS = [
    "seller_history_latest_outcome_ts",
    "route_history_latest_outcome_ts",
    "global_history_latest_outcome_ts",
]
PREDICTOR_ALLOWLIST = [
    "n_items",
    "n_distinct_products",
    "n_distinct_sellers",
    "n_distinct_categories",
    "item_revenue",
    "freight_total",
    "freight_share",
    "average_item_price",
    "maximum_item_price",
    "primary_category",
    "multi_seller_order",
    "multi_item_order",
    "customer_state",
    "primary_seller_state",
    "customer_region",
    "seller_region",
    "same_state",
    "distance_km",
    "distance_missing",
    "distinct_seller_states",
    "all_sellers_same_state_as_customer",
    "total_weight_g",
    "total_volume_cm3",
    "mean_photos_qty",
    "mean_description_length",
    "items_missing_weight",
    "items_missing_volume",
    "items_missing_photos",
    "items_missing_description",
    "static_metadata_missing_items",
    "purchase_hour",
    "purchase_day_of_week",
    "purchase_month",
    "purchase_quarter",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_brazil_holiday",
    "is_black_friday",
    "days_to_next_weekend",
    "estimated_delivery_days",
    "estimated_delivery_day_of_week",
    "estimated_delivery_is_weekend",
    "global_prior_completed_order_count",
    "global_historical_late_rate",
    "seller_prior_order_count",
    "seller_completed_order_count",
    "seller_historical_late_rate",
    "seller_max_historical_late_rate",
    "seller_average_delivery_days",
    "seller_average_delay_days",
    "seller_late_rate_last_30d",
    "seller_late_rate_last_90d",
    "seller_completed_orders_last_30d",
    "seller_completed_orders_last_90d",
    "seller_experience_days",
    "seller_cold_start",
    "sellers_without_prior_completed_history",
    "route_prior_order_count",
    "route_average_delay_days",
    "route_late_rate_last_30d",
    "route_late_rate_last_90d",
    "route_prior_completed_orders",
    "route_historical_late_rate",
    "route_average_delivery_days",
    "route_cold_start",
]


def _orders_schema():
    return pa.DataFrameSchema(
        {
            "order_id": Column(str, unique=True, nullable=False),
            "customer_unique_id": Column(str, nullable=False),
            "purchase_ts": Column(pa.DateTime, nullable=False),
            "order_status": Column(str, nullable=False),
            "label_late": Column(pd.Int64Dtype(), Check.isin([0, 1]), nullable=True),
        },
        strict=False,
        coerce=True,
    )


def _state_region(state):
    return REGIONS.get(str(state).lower()) if pd.notna(state) else None


def _is_black_friday(date):
    return bool(date.month == 11 and date.weekday() == 4 and 22 <= date.day <= 29)


def _holiday_dates(years):
    try:
        import holidays

        return set(holidays.country_holidays("BR", years=sorted(set(years))).keys())
    except (ImportError, KeyError, ValueError):
        return None


def _primary_category(categories):
    counts = pd.Series(categories).dropna().astype(str).value_counts()
    if counts.empty:
        return "__MISSING__"
    return sorted(counts[counts.eq(counts.max())].index)[0]


def _base_order_table(items, products, geo):
    """Aggregate item rows once, joining only static product attributes."""
    required = {
        "order_id",
        "order_item_id",
        "customer_unique_id",
        "product_id",
        "seller_id",
        "customer_state",
        "seller_state",
        "category_en",
        "price",
        "freight_value",
        "order_status",
        "purchase_ts",
        "estimated_delivery_ts",
        "delivered_customer_ts",
    }
    missing = required - set(items.columns)
    if missing:
        raise ValueError(f"orders_enriched is missing required columns: {sorted(missing)}")
    if products.product_id.duplicated().any():
        raise ValueError("products_enriched must contain one row per product_id")
    if items.duplicated(["order_id", "order_item_id"]).any():
        raise ValueError("Duplicate order item")
    static = products[
        ["product_id", "category_en", "weight_g", "volume_cm3", "photos_qty", "description_length"]
    ].drop_duplicates("product_id")
    work = items.copy()
    for column in ("purchase_ts", "estimated_delivery_ts", "delivered_customer_ts"):
        work[column] = pd.to_datetime(work[column], errors="coerce")
    work = work.merge(
        static.rename(columns={"category_en": "static_category_en"}),
        on="product_id",
        how="left",
        validate="many_to_one",
    )
    work["category_for_order"] = work.category_en.fillna(work.static_category_en)
    work = work.sort_values(["order_id", "order_item_id"], kind="stable")
    work = work.assign(
        price_num=pd.to_numeric(work.price, errors="coerce"),
        freight_num=pd.to_numeric(work.freight_value, errors="coerce"),
    )
    work["metadata_missing"] = (
        work[["weight_g", "volume_cm3", "photos_qty", "description_length"]].isna().any(axis=1)
    )
    work["seller_state_matches"] = work.seller_state.astype("string").eq(
        work.customer_state.astype("string")
    )
    sorted_work = work.sort_values(["order_id", "order_item_id"], kind="stable")
    first = sorted_work.drop_duplicates("order_id").set_index("order_id")
    grouped = work.groupby("order_id", sort=False, observed=True)
    orders = grouped.agg(
        customer_unique_id=("customer_unique_id", "first"),
        purchase_ts=("purchase_ts", "first"),
        estimated_delivery_ts=("estimated_delivery_ts", "first"),
        delivered_customer_ts=("delivered_customer_ts", "first"),
        order_status=("order_status", "first"),
        customer_state=("customer_state", "first"),
        n_items=("order_item_id", "size"),
        n_distinct_products=("product_id", "nunique"),
        n_distinct_sellers=("seller_id", "nunique"),
        n_distinct_categories=("category_for_order", "nunique"),
        item_revenue=("price_num", "sum"),
        freight_total=("freight_num", "sum"),
        average_item_price=("price_num", "mean"),
        maximum_item_price=("price_num", "max"),
        total_weight_g=("weight_g", "sum"),
        total_volume_cm3=("volume_cm3", "sum"),
        mean_photos_qty=("photos_qty", "mean"),
        mean_description_length=("description_length", "mean"),
        items_missing_weight=("weight_g", "count"),
        items_missing_volume=("volume_cm3", "count"),
        items_missing_photos=("photos_qty", "count"),
        items_missing_description=("description_length", "count"),
        static_metadata_missing_items=("metadata_missing", "sum"),
        distinct_seller_states=("seller_state", "nunique"),
        any_seller_state_matches_customer=("seller_state_matches", "all"),
    )
    for field in ("weight", "volume", "photos", "description"):
        orders[f"items_missing_{field}"] = orders.n_items - orders[f"items_missing_{field}"]
    orders["primary_seller_id"] = first.seller_id.astype(str)
    orders["primary_seller_state"] = first.seller_state
    orders["same_state"] = (
        orders.customer_state.astype("string")
        .eq(orders.primary_seller_state.astype("string"))
        .fillna(False)
    )
    orders["all_sellers_same_state_as_customer"] = (
        orders.any_seller_state_matches_customer & orders.customer_state.notna()
    )
    orders["multi_seller_order"] = orders.n_distinct_sellers.gt(1)
    orders["multi_item_order"] = orders.n_items.gt(1)
    orders["freight_share"] = np.divide(
        orders.freight_total,
        orders.item_revenue + orders.freight_total,
        out=np.zeros(len(orders), dtype=float),
        where=(orders.item_revenue + orders.freight_total).to_numpy() > 0,
    )
    category_counts = (
        work.dropna(subset=["category_for_order"])
        .groupby(["order_id", "category_for_order"], observed=True)
        .size()
        .rename("category_count")
        .reset_index()
        .sort_values(
            ["order_id", "category_count", "category_for_order"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop_duplicates("order_id")
        .set_index("order_id")["category_for_order"]
    )
    orders["primary_category"] = (
        category_counts.reindex(orders.index).astype("string").fillna("__MISSING__")
    )
    orders.index = orders.index.astype(str)
    orders.index.name = "order_id"
    orders = orders.reset_index()
    if orders.order_id.duplicated().any():
        raise AssertionError("Order aggregation generated duplicate order_id rows")
    if geo.order_id.duplicated().any():
        raise ValueError("order_geo must contain one row per order_id")
    geo_columns = [
        "order_id",
        "customer_lat",
        "customer_lng",
        "seller_lat",
        "seller_lng",
    ]
    orders = orders.merge(geo[geo_columns], on="order_id", how="left", validate="one_to_one")
    distance = haversine_km(
        orders.customer_lat, orders.customer_lng, orders.seller_lat, orders.seller_lng
    )
    orders["distance_km"] = distance
    orders["distance_missing"] = ~np.isfinite(distance)
    orders.loc[orders.distance_missing, "distance_km"] = np.nan
    return orders


def _calendar_features(orders):
    purchase = orders.purchase_ts
    promised = orders.estimated_delivery_ts
    date = purchase.dt.normalize()
    holiday_set = _holiday_dates(purchase.dt.year.dropna().unique())
    days_to_weekend = np.where(purchase.dt.dayofweek.ge(5), 0, 5 - purchase.dt.dayofweek)
    orders["purchase_hour"] = purchase.dt.hour
    orders["purchase_day_of_week"] = purchase.dt.dayofweek
    orders["purchase_month"] = purchase.dt.month
    orders["purchase_quarter"] = purchase.dt.quarter
    orders["is_weekend"] = purchase.dt.dayofweek.ge(5)
    orders["is_month_start"] = date.dt.is_month_start
    orders["is_month_end"] = date.dt.is_month_end
    orders["is_brazil_holiday"] = (
        purchase.dt.date.isin(holiday_set) if holiday_set is not None else False
    )
    orders["is_black_friday"] = purchase.map(_is_black_friday)
    orders["days_to_next_weekend"] = days_to_weekend.astype(int)
    orders["estimated_delivery_days"] = (promised - purchase).dt.total_seconds() / 86400.0
    orders["estimated_delivery_day_of_week"] = promised.dt.dayofweek
    orders["estimated_delivery_is_weekend"] = promised.dt.dayofweek.ge(5)
    orders["customer_region"] = orders.customer_state.map(_state_region).fillna("__MISSING__")
    orders["seller_region"] = orders.primary_seller_state.map(_state_region).fillna("__MISSING__")
    return orders, holiday_set is not None


def _asof_event_features(query, events, key_column, *, time_column="purchase_ts"):
    """Return prefix and rolling event aggregates using strict searchsorted as-of joins."""
    columns = [
        "prior_count",
        "prior_late_count",
        "prior_delivery_days_sum",
        "prior_delay_days_sum",
        "last30_count",
        "last30_late_count",
        "last90_count",
        "last90_late_count",
        "latest_outcome_ts",
        "first_prior_purchase_ts",
    ]
    output = pd.DataFrame(index=query.index, columns=columns)
    output[columns[:-2]] = 0.0
    output[columns[-2:]] = pd.NaT
    if events.empty:
        return output
    grouped_events = {
        key: frame.sort_values("available_ts", kind="stable").reset_index(drop=True)
        for key, frame in events.groupby(key_column, sort=False, dropna=True)
    }
    for key, queries in query.groupby(key_column, sort=False, dropna=True):
        event_frame = grouped_events.get(key)
        if event_frame is None or event_frame.empty:
            continue
        event_ns = event_frame.available_ts.to_numpy(dtype="datetime64[ns]").astype("int64")
        query_ns = (
            pd.to_datetime(queries[time_column]).to_numpy(dtype="datetime64[ns]").astype("int64")
        )
        right = np.searchsorted(event_ns, query_ns, side="left")
        late = event_frame.late.to_numpy(dtype=float)
        delivery = event_frame.delivery_days.to_numpy(dtype=float)
        delay = event_frame.delay_days.to_numpy(dtype=float)
        late_prefix = np.r_[0.0, np.cumsum(late)]
        delivery_prefix = np.r_[0.0, np.cumsum(delivery)]
        delay_prefix = np.r_[0.0, np.cumsum(delay)]
        query_ts = pd.to_datetime(queries[time_column]).to_numpy(dtype="datetime64[ns]")
        short, long = DELAY_PARAMS["seller_history_windows_days"]
        start30 = query_ts - np.timedelta64(short, "D")
        start90 = query_ts - np.timedelta64(long, "D")
        left30 = np.minimum(np.searchsorted(event_ns, start30.astype("int64"), side="left"), right)
        left90 = np.minimum(np.searchsorted(event_ns, start90.astype("int64"), side="left"), right)
        idx = queries.index
        output.loc[idx, "prior_count"] = right
        output.loc[idx, "prior_late_count"] = late_prefix[right]
        output.loc[idx, "prior_delivery_days_sum"] = delivery_prefix[right]
        output.loc[idx, "prior_delay_days_sum"] = delay_prefix[right]
        output.loc[idx, "last30_count"] = right - left30
        output.loc[idx, "last30_late_count"] = late_prefix[right] - late_prefix[left30]
        output.loc[idx, "last90_count"] = right - left90
        output.loc[idx, "last90_late_count"] = late_prefix[right] - late_prefix[left90]
        latest_pos = np.maximum(right - 1, 0)
        latest_values = event_frame.available_ts.iloc[latest_pos].to_numpy()
        output.loc[idx, "latest_outcome_ts"] = np.where(right > 0, latest_values, pd.NaT)
    return output


def _purchase_history_counts(query, purchases, key_column):
    """Prior distinct seller/order exposure and first prior purchase by seller."""
    result = pd.DataFrame(index=query.index, columns=["prior_orders", "first_prior_purchase_ts"])
    result["prior_orders"] = 0
    result["first_prior_purchase_ts"] = pd.NaT
    if purchases.empty:
        return result
    groups = {
        key: frame.sort_values("purchase_ts", kind="stable").reset_index(drop=True)
        for key, frame in purchases.groupby(key_column, sort=False, dropna=True)
    }
    for key, queries in query.groupby(key_column, sort=False, dropna=True):
        events = groups.get(key)
        if events is None:
            continue
        event_ns = events.purchase_ts.to_numpy(dtype="datetime64[ns]").astype("int64")
        query_ns = (
            pd.to_datetime(queries.purchase_ts).to_numpy(dtype="datetime64[ns]").astype("int64")
        )
        right = np.searchsorted(event_ns, query_ns, side="left")
        first = events.purchase_ts.iloc[np.zeros(len(queries), dtype=int)].to_numpy()
        result.loc[queries.index, "prior_orders"] = right
        result.loc[queries.index, "first_prior_purchase_ts"] = np.where(right > 0, first, pd.NaT)
    return result


def _event_table(order_table, seller_pairs, key_column, *, route=False):
    values = order_table.loc[
        order_table.label_late.notna() & order_table.label_available_ts.notna(),
        ["order_id", "label_late", "label_available_ts", "delivery_days", "delay_days"],
    ]
    base = seller_pairs[["order_id", key_column]].drop_duplicates()
    events = base.merge(values, on="order_id", how="inner", validate="many_to_one")
    events = events.rename(columns={"label_available_ts": "available_ts", "label_late": "late"})
    return events[[key_column, "available_ts", "late", "delivery_days", "delay_days"]]


def _attach_historical_features(orders, item_rows, settings=DELAY_PARAMS):
    """Attach seller, route, and global history known strictly before purchase_ts."""
    order_target = orders[
        ["order_id", "purchase_ts", "delivered_customer_ts", "estimated_delivery_ts", "label_late"]
    ].copy()
    order_target["label_available_ts"] = order_target.delivered_customer_ts.where(
        order_target.label_late.notna()
    )
    order_target["delivery_days"] = (
        order_target.delivered_customer_ts - order_target.purchase_ts
    ).dt.total_seconds() / 86400
    order_target["delay_days"] = (
        order_target.delivered_customer_ts - order_target.estimated_delivery_ts
    ).dt.total_seconds() / 86400
    seller_pairs = (
        item_rows[["order_id", "seller_id", "purchase_ts", "customer_state", "seller_state"]]
        .drop_duplicates(["order_id", "seller_id"])
        .reset_index(drop=True)
    )
    seller_pairs["seller_id"] = seller_pairs.seller_id.astype(str)
    seller_pairs["pair_row"] = np.arange(len(seller_pairs))
    seller_purchase = seller_pairs[["seller_id", "order_id", "purchase_ts"]].drop_duplicates(
        ["seller_id", "order_id"]
    )
    seller_purchase_events = seller_purchase.rename(columns={"purchase_ts": "available_ts"}).assign(
        late=0.0, delivery_days=0.0, delay_days=0.0
    )
    seller_events = _event_table(order_target, seller_pairs, "seller_id")
    seller_query = seller_pairs[["pair_row", "seller_id", "purchase_ts"]].set_index("pair_row")
    seller_history = _asof_event_features(seller_query, seller_events, "seller_id")
    seller_prior = _purchase_history_counts(
        seller_query,
        seller_purchase_events.rename(columns={"available_ts": "purchase_ts"}),
        "seller_id",
    )
    seller_history["prior_orders"] = seller_prior.prior_orders
    seller_history["first_prior_purchase_ts"] = seller_prior.first_prior_purchase_ts
    prior_count = seller_history.prior_count.astype(float)
    global_events = order_target.loc[
        order_target.label_late.notna(),
        ["label_available_ts", "label_late", "delivery_days", "delay_days"],
    ].rename(columns={"label_available_ts": "available_ts", "label_late": "late"})
    global_events["global_key"] = "__global__"
    global_query = orders[["order_id", "purchase_ts"]].copy()
    global_query["global_key"] = "__global__"
    global_query = global_query.set_index("order_id")
    global_history = _asof_event_features(global_query, global_events, "global_key")
    global_count = global_history.prior_count.astype(float)
    global_rate = np.divide(
        global_history.prior_late_count.astype(float),
        global_count,
        out=np.full(len(global_count), float(settings["cold_start_global_late_rate"])),
        where=global_count.to_numpy() > 0,
    )
    global_map = pd.Series(global_rate, index=global_history.index)
    seller_history["global_rate"] = seller_pairs.set_index("pair_row").order_id.map(global_map)
    alpha = float(settings["seller_smoothing_alpha"])
    seller_history["historical_rate"] = (
        seller_history.prior_late_count.astype(float) + alpha * seller_history.global_rate
    ) / (prior_count + alpha)
    for window in settings["seller_history_windows_days"]:
        count = seller_history[f"last{window}_count"].astype(float)
        late_count = seller_history[f"last{window}_late_count"].astype(float)
        seller_history[f"late_rate_{window}"] = (
            late_count + alpha * seller_history.global_rate
        ) / (count + alpha)
    seller_history["average_delivery_days"] = np.divide(
        seller_history.prior_delivery_days_sum.astype(float),
        prior_count,
        out=np.full(len(prior_count), np.nan),
        where=prior_count.to_numpy() > 0,
    )
    seller_history["average_delay_days"] = np.divide(
        seller_history.prior_delay_days_sum.astype(float),
        prior_count,
        out=np.full(len(prior_count), np.nan),
        where=prior_count.to_numpy() > 0,
    )
    first_purchase = pd.to_datetime(seller_history.first_prior_purchase_ts, errors="coerce")
    pair_times = seller_pairs.set_index("pair_row").purchase_ts
    seller_history["experience_days"] = (
        (pair_times - first_purchase).dt.total_seconds().div(86400).fillna(0).clip(lower=0)
    )
    seller_history["no_completed_history"] = prior_count.eq(0)
    seller_history["order_id"] = seller_pairs.set_index("pair_row").order_id
    seller_order = seller_history.groupby("order_id").agg(
        seller_prior_order_count=("prior_orders", "sum"),
        seller_completed_order_count=("prior_count", "sum"),
        seller_historical_late_rate=("historical_rate", "mean"),
        seller_max_historical_late_rate=("historical_rate", "max"),
        seller_average_delivery_days=("average_delivery_days", "mean"),
        seller_average_delay_days=("average_delay_days", "mean"),
        seller_late_rate_last_30d=("late_rate_30", "mean"),
        seller_late_rate_last_90d=("late_rate_90", "mean"),
        seller_completed_orders_last_30d=("last30_count", "sum"),
        seller_completed_orders_last_90d=("last90_count", "sum"),
        seller_experience_days=("experience_days", "mean"),
        sellers_without_prior_completed_history=("no_completed_history", "sum"),
        seller_history_latest_outcome_ts=("latest_outcome_ts", "max"),
    )
    seller_order["seller_cold_start"] = seller_order.seller_completed_order_count.eq(0)
    orders = orders.merge(seller_order, on="order_id", how="left", validate="one_to_one")
    orders = orders.merge(
        global_history[["prior_count", "latest_outcome_ts"]]
        .rename(
            columns={
                "prior_count": "global_prior_completed_order_count",
                "latest_outcome_ts": "global_history_latest_outcome_ts",
            }
        )
        .assign(global_historical_late_rate=global_rate),
        left_on="order_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    orders["global_historical_late_rate"] = orders.global_historical_late_rate.fillna(
        float(settings["cold_start_global_late_rate"])
    )

    seller_pairs["route_key"] = (
        seller_pairs.customer_state.fillna("__MISSING__").astype(str)
        + "|"
        + seller_pairs.seller_state.fillna("__MISSING__").astype(str)
    )
    route_pairs = (
        seller_pairs[["order_id", "route_key", "purchase_ts"]]
        .drop_duplicates(["order_id", "route_key"])
        .copy()
    )
    route_events = _event_table(order_target, route_pairs, "route_key")
    route_pairs["route_row"] = np.arange(len(route_pairs))
    route_query = route_pairs[["route_row", "order_id", "route_key", "purchase_ts"]].set_index(
        "route_row"
    )
    route_history = _asof_event_features(route_query, route_events, "route_key")
    route_history["global_rate"] = route_query.order_id.map(global_map).to_numpy()
    route_count = route_history.prior_count.astype(float)
    route_history["historical_rate"] = (
        route_history.prior_late_count.astype(float) + alpha * route_history.global_rate
    ) / (route_count + alpha)
    route_history["average_delivery_days"] = np.divide(
        route_history.prior_delivery_days_sum.astype(float),
        route_count,
        out=np.full(len(route_count), np.nan),
        where=route_count.to_numpy() > 0,
    )
    route_history["prior_orders"] = _purchase_history_counts(
        route_query, route_pairs, "route_key"
    ).prior_orders
    route_history["average_delay_days"] = route_history.prior_delay_days_sum.div(
        route_count.replace(0, np.nan)
    )
    for window in settings["seller_history_windows_days"]:
        route_history[f"late_rate_{window}"] = (
            route_history[f"last{window}_late_count"] + alpha * route_history.global_rate
        ) / (route_history[f"last{window}_count"] + alpha)
    route_history["no_history"] = route_count.eq(0)
    route_history["order_id"] = route_query.order_id
    route_order = route_history.groupby("order_id").agg(
        route_prior_order_count=("prior_orders", "sum"),
        route_average_delay_days=("average_delay_days", "mean"),
        route_late_rate_last_30d=("late_rate_30", "mean"),
        route_late_rate_last_90d=("late_rate_90", "mean"),
        route_prior_completed_orders=("prior_count", "sum"),
        route_historical_late_rate=("historical_rate", "mean"),
        route_average_delivery_days=("average_delivery_days", "mean"),
        route_cold_start=("no_history", "all"),
        route_history_latest_outcome_ts=("latest_outcome_ts", "max"),
    )
    orders = orders.merge(route_order, on="order_id", how="left", validate="one_to_one")
    orders["global_prior_completed_order_count"] = orders.global_prior_completed_order_count.fillna(
        0
    )
    for column in (
        "seller_prior_order_count",
        "seller_completed_order_count",
        "seller_completed_orders_last_30d",
        "seller_completed_orders_last_90d",
        "sellers_without_prior_completed_history",
        "route_prior_completed_orders",
    ):
        orders[column] = orders[column].fillna(0).astype(int)
    orders["seller_historical_late_rate"] = orders.seller_historical_late_rate.fillna(
        orders.global_historical_late_rate
    )
    orders["seller_max_historical_late_rate"] = orders.seller_max_historical_late_rate.fillna(
        orders.global_historical_late_rate
    )
    for column in ("seller_late_rate_last_30d", "seller_late_rate_last_90d"):
        orders[column] = orders[column].fillna(orders.global_historical_late_rate)
    orders["route_historical_late_rate"] = orders.route_historical_late_rate.fillna(
        orders.global_historical_late_rate
    )
    orders["seller_cold_start"] = orders.seller_cold_start.fillna(True).astype(bool)
    orders["route_cold_start"] = orders.route_cold_start.fillna(True).astype(bool)
    for column in PROVENANCE_COLUMNS:
        if column not in orders:
            orders[column] = pd.NaT
    for column in PROVENANCE_COLUMNS:
        available = orders[column].notna()
        if not orders.loc[available, column].lt(orders.loc[available, "purchase_ts"]).all():
            raise AssertionError(
                f"Historical feature provenance violates strict time order: {column}"
            )
    cold = orders.seller_cold_start
    np.testing.assert_allclose(
        orders.loc[cold, "seller_historical_late_rate"],
        orders.loc[cold, "global_historical_late_rate"],
    )
    return orders


def make_order_features(orders_path=None, geo_path=None, product_path=None, *, params=None):
    """Create the full order-grain feature table, labels, maturity and split metadata."""
    settings = params or PARAMS
    delay_params = settings["delay"]
    orders_path = orders_path or DATA_PROCESSED / "orders_enriched.parquet"
    geo_path = geo_path or DATA_PROCESSED / "order_geo.parquet"
    product_path = product_path or DATA_PROCESSED / "products_enriched.parquet"
    items = pd.read_parquet(orders_path)
    geo = pd.read_parquet(geo_path)
    products = pd.read_parquet(product_path)
    orders = _base_order_table(items, products, geo)
    orders, holiday_available = _calendar_features(orders)
    delivered = orders.order_status.isin(settings["common"]["valid_statuses"])
    actual = orders.delivered_customer_ts
    estimate = orders.estimated_delivery_ts
    valid_label = delivered & actual.ge(orders.purchase_ts) & estimate.ge(orders.purchase_ts)
    exclusions = {
        "outside_valid_status": int((~delivered).sum()),
        "missing_actual": int((delivered & actual.isna()).sum()),
        "missing_estimate": int((delivered & estimate.isna()).sum()),
        "invalid_actual": int((delivered & actual.lt(orders.purchase_ts)).sum()),
        "invalid_estimate": int((delivered & estimate.lt(orders.purchase_ts)).sum()),
    }
    orders["label_late"] = pd.Series(pd.NA, index=orders.index, dtype="Int64")
    orders.loc[valid_label, "label_late"] = (
        orders.loc[valid_label, "delivered_customer_ts"]
        .gt(orders.loc[valid_label, "estimated_delivery_ts"])
        .astype(int)
    )
    orders["label_available_ts"] = orders.delivered_customer_ts.where(valid_label)
    orders["delivery_days"] = (
        orders.delivered_customer_ts - orders.purchase_ts
    ).dt.total_seconds() / 86400
    orders["delay_days"] = (
        orders.delivered_customer_ts - orders.estimated_delivery_ts
    ).dt.total_seconds() / 86400
    orders["label_late_calendar_day"] = pd.Series(pd.NA, index=orders.index, dtype="Int64")
    development = orders.purchase_ts.le(
        pd.Timestamp(delay_params["train_end"]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    ) | orders.purchase_ts.between(
        pd.Timestamp(delay_params["validation_start"]),
        pd.Timestamp(delay_params["validation_end"])
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1),
    )
    sensitivity_valid = development & valid_label
    orders.loc[sensitivity_valid, "label_late_calendar_day"] = (
        orders.loc[sensitivity_valid, "delivered_customer_ts"].dt.normalize()
        > orders.loc[sensitivity_valid, "estimated_delivery_ts"].dt.normalize()
    ).astype(int)
    orders["split"] = "purged_or_out_of_range"
    train_end = (
        pd.Timestamp(delay_params["train_end"]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    )
    val_start = pd.Timestamp(delay_params["validation_start"])
    val_end = (
        pd.Timestamp(delay_params["validation_end"])
        + pd.Timedelta(days=1)
        - pd.Timedelta(nanoseconds=1)
    )
    test_start = pd.Timestamp(delay_params["test_start"])
    test_end = (
        pd.Timestamp(delay_params["test_end"]) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    )
    obs_cutoff = pd.Timestamp(delay_params["observation_cutoff"])
    source_max = orders.delivered_customer_ts.max()
    if not train_end < val_start <= val_end < test_start <= test_end <= obs_cutoff:
        raise ValueError("Overlapping or immature delay split configuration")
    if source_max < obs_cutoff:
        raise ValueError("Configured observation cutoff exceeds local delivery event coverage")
    train_candidate = orders.purchase_ts.le(train_end)
    val_candidate = orders.purchase_ts.between(val_start, val_end)
    test_candidate = orders.purchase_ts.between(test_start, test_end)
    orders.loc[train_candidate, "split"] = "train"
    orders.loc[val_candidate, "split"] = "validation"
    orders.loc[test_candidate, "split"] = "test"
    eligible = pd.Series(False, index=orders.index)
    eligible |= train_candidate & valid_label & orders.delivered_customer_ts.lt(val_start)
    eligible |= val_candidate & valid_label & orders.delivered_customer_ts.lt(test_start)
    eligible |= test_candidate & valid_label & orders.delivered_customer_ts.le(obs_cutoff)
    orders["label_eligible"] = eligible
    orders["observation_cutoff"] = obs_cutoff
    orders = _attach_historical_features(orders, items, delay_params)
    for state_column in ("customer_state", "primary_seller_state", "primary_category"):
        orders[state_column] = orders[state_column].fillna("__MISSING__").astype(str)
    orders = _orders_schema().validate(orders, lazy=True)
    for column in PROVENANCE_COLUMNS:
        mask = orders[column].notna()
        if not orders.loc[mask, column].lt(orders.loc[mask, "purchase_ts"]).all():
            raise AssertionError(f"{column} includes an outcome unavailable at purchase")
    metadata = {
        "exclusions": exclusions,
        "rows": int(len(orders)),
        "unique_order_ids": int(orders.order_id.nunique()),
        "source_item_rows": int(len(items)),
        "source_data_version": _read_data_version(),
        "observation_cutoff": str(obs_cutoff),
        "source_latest_delivery": str(source_max),
        "holiday_calendar_available": bool(holiday_available),
        "predictor_allowlist": PREDICTOR_ALLOWLIST,
        "static_product_columns_used": [
            "weight_g",
            "volume_cm3",
            "photos_qty",
            "description_length",
            "category_en",
        ],
        "historical_event_availability": "strictly before purchase_ts; tied timestamps excluded",
        "splits": {},
    }
    for split in ("train", "validation", "test"):
        split_rows = orders.loc[orders.split.eq(split)]
        selected = split_rows.loc[split_rows.label_eligible]
        metadata["splits"][split] = {
            "candidate_orders": int(len(split_rows)),
            "eligible_orders": int(len(selected)),
            "late_orders": int(selected.label_late.sum()),
            "prevalence": float(selected.label_late.mean()) if len(selected) else None,
            "purchase_min": str(split_rows.purchase_ts.min()),
            "purchase_max": str(split_rows.purchase_ts.max()),
            "label_available_max": str(selected.label_available_ts.max()),
        }
    if orders.order_id.duplicated().any():
        raise AssertionError("Order-level delay feature table has duplicate order_id")
    return orders, metadata


def _read_data_version():
    path = DATA_PROCESSED / "manifest.json"
    try:
        return str(json.loads(path.read_text(encoding="utf-8"))["data_version"])
    except (OSError, KeyError, json.JSONDecodeError):
        return "local-parquet"


def build_and_save(output_dir=None, *, orders_path=None, geo_path=None, product_path=None):
    output = Path(output_dir or DELAY_DIR)
    output.mkdir(parents=True, exist_ok=True)
    frame, metadata = make_order_features(orders_path, geo_path, product_path)
    if orders_path is None:
        reference = (
            pd.read_parquet(
                DATA_PROCESSED / "customer_orders.parquet",
                columns=["order_id", "item_revenue", "freight"],
            )
            .set_index("order_id")
            .sort_index()
        )
        delivered = frame[frame.order_status.isin(PARAMS["common"]["valid_statuses"])]
        actual = delivered.set_index("order_id").sort_index()
        if not reference.index.is_unique or not reference.index.equals(actual.index):
            raise ValueError("Customer orders differ from delivered order IDs")
        np.testing.assert_allclose(reference.item_revenue, actual.item_revenue, rtol=0, atol=1e-6)
        np.testing.assert_allclose(reference.freight, actual.freight_total, rtol=0, atol=1e-6)
        metadata["reconciliation"] = {
            "delivered_orders": len(actual),
            "merchandise_brl": round(actual.item_revenue.sum(), 2),
            "freight_brl": round(actual.freight_total.sum(), 2),
        }
    frame.to_parquet(output / "order_features_all.parquet", index=False)
    for split in ("train", "validation", "test"):
        subset = frame.loc[frame.split.eq(split) & frame.label_eligible].copy()
        name = "val" if split == "validation" else split
        subset.to_parquet(output / f"order_features_{name}.parquet", index=False)
    (output / "feature_build_manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Built {len(frame):,} one-row-per-order records; split counts: {metadata['splits']}")
    return frame, metadata
