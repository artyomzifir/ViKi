"""A fixed temporal split used before completion, seeding and optimization."""


def split_observations(entries):
    train, validation = [], []
    for camera in sorted({r["camera"] for r in entries}):
        group = sorted([r for r in entries if r["camera"] == camera], key=lambda r:r["frame"])
        if len(group) < 3:
            train.extend(group)
        else:
            holdout = group[len(group)//2]
            validation.append(holdout)
            train.extend(r for r in group if r is not holdout)
    return train, validation
