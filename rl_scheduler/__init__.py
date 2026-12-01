"""Learned scheduler (M4). Simple use: `from rl_scheduler import load, schedule`."""


def load(*args, **kwargs):
    from rl_scheduler.api import load as _load
    return _load(*args, **kwargs)


def schedule(*args, **kwargs):
    from rl_scheduler.api import schedule as _schedule
    return _schedule(*args, **kwargs)
