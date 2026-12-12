from collections import defaultdict
import math

def grouped_cv(values, groups):
    grouped = defaultdict(list)
    for value, group in zip(values, groups):
        grouped[group].append(value)
    result = {}
    for group, nums in grouped.items():
        n = len(nums)
        if n < 2:
            result[group] = None
            continue
        mean = sum(nums) / n
        if mean == 0:
            result[group] = None
            continue
        variance = sum((x - mean) ** 2 for x in nums) / (n - 1)
        std = math.sqrt(variance)
        result[group] = (1 + 1 / (4 * n)) * std / abs(mean)
    return result