import albumentations as A


class BalancedRandomScale(A.RandomScale):
    """
    A balanced variant of :class:`albumentations.RandomScale` that ensures
    downscaling and upscaling are sampled with equal probability.

    See A.Affine - balanced_scale

    """

    def get_params(self) -> dict[str, float]:
        """Get parameters for the transform.

        Returns:
            dict[str, float]: Dictionary with parameters.

        """
        value = [val + 1 for val in self.scale_limit]
        lower_interval = (value[0], 1.0) if value[0] < 1 else None
        upper_interval = (1.0, value[1]) if value[1] > 1 else None

        if lower_interval is not None and upper_interval is not None:
            selected_interval = self.py_random.choice(
                [lower_interval, upper_interval],
            )
        elif lower_interval is not None:
            selected_interval = lower_interval
        elif upper_interval is not None:
            selected_interval = upper_interval
        else:
            # No valid interval — scale range only contains 1.0
            return {"scale": 1}

        # Sample scale uniformly from the selected interval
        return {"scale": self.py_random.uniform(*selected_interval)}
