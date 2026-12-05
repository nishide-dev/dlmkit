"""The built-in tasks of :mod:`dlmkit.evaluation`, one module per task, and
the base the prompted tasks share.

Internal organisation: the public names are imported from
:mod:`dlmkit.evaluation`. This package imports nothing, so that a built-in
task is registered when its own module is first imported (by the lookup of
its name, or by the use of one of its names), not when another task's is.
"""
