"""Importable wrapper for a fitted customer segmentation pipeline."""


class CustomerSegmentationModel:
    """Expose predictions from a fitted transform and clustering estimator."""

    def __init__(self, pipeline, category_map, segment_names, metadata):
        self.pipeline = pipeline
        self.category_map = dict(category_map)
        self.segment_names = dict(segment_names)
        self.metadata = dict(metadata)

    def predict(self, frame):
        # Lazy import avoids a cycle while keeping pickle's module path stable.
        from .segmentation import prepare_features

        features = prepare_features(frame, self.category_map)
        return self.pipeline.predict(features).astype(int)
