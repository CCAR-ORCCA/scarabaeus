# SPDX-FileCopyrightText: 2026 Orbital Research Cluster for Celestial Applications (ORCCA) Lab, University of Colorado at Boulder
# SPDX-License-Identifier: ISC
import contextlib
import contextvars
import numbers


class Verbosity:
    """How much the propagation, measurement and estimation runs print.

    Three levels:

    * ``0`` (:attr:`QUIET`): nothing. Warnings still go through
      :mod:`warnings`.
    * ``1`` (:attr:`SUMMARY`): one line per call -- a propagation, a measurement
      dataset, the setup of a filter -- and one per iteration of
      :meth:`~scarabaeus.FilterOD.fit` or outer iteration of
      :meth:`~scarabaeus.MultiFilterOD.fit`. The stages a call runs inside it
      (the propagation and the datasets a filter builds, the arcs of a
      multi-arc fit, the legs of a scenario) print nothing of their own.
    * ``2`` (:attr:`FULL`): banners, progress bars and the per-epoch lines of
      the filters, in every stage.

    Every call prints in one format. Each line starts with the class that
    prints it, ``LKF: iteration 2, ...``; at ``1`` a call prints one such line
    when it is done, with its run time. At ``2`` it prints the same line,
    after a :meth:`banner` opening the call (a :meth:`heading` for a call run
    inside another), a :meth:`heading` opening each of its stages (an
    iteration, a segment, an arc), detail lines indented by two spaces, and
    progress bars.

    The level is the library default (:meth:`set`, ``scb.set_verbosity``),
    ``1`` until it is set. Every ``verbose`` (and Propagator
    ``display_progress``) argument takes a level too, for that call alone:
    ``None`` follows the default, ``False`` is ``0`` and ``True`` is ``2``.
    A call never prints more than the call it runs inside: an outer call at
    level ``1`` silences its stages, whatever they were asked for.

    A report -- a method whose job is to print, such as
    :meth:`~scarabaeus.SolutionOD.print_stats` or
    :meth:`~scarabaeus.SpiceManager.print_kernels` -- prints when it is
    called, whatever the default, in the same format: a :meth:`banner`, a
    :meth:`heading` for each section, and detail lines indented by two
    spaces (:meth:`fields`). Failures that do not stop a run go through
    :mod:`warnings`, with the same ``Class:`` prefix.

    Examples
    --------
    >>> scb.set_verbosity(0)              # silence the session
    >>> lkf.fit(verbose=2)                # but show this fit in full
    >>> with scb.Verbosity.scope(0):      # silence a block
    ...     prop.propagate()

    See Also
    --------
    scarabaeus.Propagator.propagate, scarabaeus.FilterOD.fit,
    scarabaeus.Measurement.generate_measurement_dataset
    """

    class InvalidVerbosityError(ValueError):
        """Raised for a level that is not ``None``, a bool, or 0, 1 or 2."""

    QUIET = 0
    SUMMARY = 1
    FULL = 2

    # Width of the rules around a banner
    WIDTH = 80

    _level = SUMMARY
    # The most an enclosing call lets its stages print; None outside any
    _cap = contextvars.ContextVar("scarabaeus_verbosity_cap", default=None)

    @classmethod
    def set(cls, level) -> None:
        """
        Set the library default.

        Parameters
        ----------
        level : int or bool
            0, 1 or 2; ``False`` is 0 and ``True`` is 2.

        Raises
        ------
        Verbosity.InvalidVerbosityError
            For anything else, ``None`` included.
        """
        if level is None:
            raise cls.InvalidVerbosityError(
                "The default verbosity must be 0, 1 or 2 (or a bool), not None."
            )
        cls._level = cls._as_level(level)

    @classmethod
    def get(cls) -> int:
        """The library default, 0, 1 or 2."""
        return cls._level

    @classmethod
    def resolve(cls, verbose=None) -> int:
        """
        The level a call runs at.

        Parameters
        ----------
        verbose : int, bool or None, optional
            The level the call was given; ``None`` (the default) for none.

        Returns
        -------
        int
            ``verbose`` as a level, or the default when it is ``None``; inside
            :meth:`scope`, at most the scope's level, and that level when
            ``verbose`` is ``None``.

        Raises
        ------
        Verbosity.InvalidVerbosityError
            If ``verbose`` is not ``None``, a bool, or 0, 1 or 2.
        """
        cap = cls._cap.get()
        if verbose is None:
            return cls._level if cap is None else cap
        level = cls._as_level(verbose)
        return level if cap is None else min(level, cap)

    @classmethod
    def normalize(cls, verbose):
        """
        A setting kept to resolve later: ``None``, or ``verbose`` as 0, 1 or 2.

        Raises
        ------
        Verbosity.InvalidVerbosityError
            If ``verbose`` is not ``None``, a bool, or 0, 1 or 2.
        """
        return None if verbose is None else cls._as_level(verbose)

    @staticmethod
    def inner(level: int) -> int:
        """
        The level of the stages a call at ``level`` runs: its own at
        :attr:`FULL`, :attr:`QUIET` below, where the call prints their summary.
        """
        return Verbosity.FULL if level >= Verbosity.FULL else Verbosity.QUIET

    @classmethod
    @contextlib.contextmanager
    def scope(cls, level):
        """
        Print at most at ``level`` inside the ``with`` block.

        Parameters
        ----------
        level : int or bool
            0, 1 or 2; ``False`` is 0 and ``True`` is 2. A scope inside
            another keeps the lower of the two.
        """
        level = cls._as_level(level)
        cap = cls._cap.get()
        token = cls._cap.set(level if cap is None else min(level, cap))
        try:
            yield
        finally:
            cls._cap.reset(token)

    @classmethod
    def banner(cls, title: str) -> None:
        """
        Print the banner opening a call at full verbosity: a blank line, then
        ``title`` between two rules; inside a :meth:`scope`, where the call
        is a stage of another, its :meth:`heading`.

        Parameters
        ----------
        title : str
            ``"<Class>: <what the call does>"``.
        """
        if cls._cap.get() is not None:
            cls.heading(title)
            return
        print()
        print("=" * cls.WIDTH)
        print(title)
        print("=" * cls.WIDTH)

    @staticmethod
    def heading(title: str) -> None:
        """
        Print the heading opening a stage of a call at full verbosity: a blank
        line, then ``--- title ---``.

        Parameters
        ----------
        title : str
            ``"<Class>: <stage>"``.
        """
        print()
        print(f"--- {title} ---")

    @staticmethod
    def fields(rows, indent: int = 2) -> None:
        """
        Print ``(label, value)`` rows as detail lines, ``label: value``, with
        the values aligned.

        Parameters
        ----------
        rows : iterable of (str, object)
            The labels and their values, printed with :func:`str`.
        indent : int, optional
            Spaces before each line. Defaults to ``2``.
        """
        rows = list(rows)
        if not rows:
            return
        width = max(len(label) for label, _ in rows) + 1
        for label, value in rows:
            print(f"{' ' * indent}{label + ':':<{width}} {value}")

    @classmethod
    def _as_level(cls, verbose) -> int:
        """``verbose`` as 0, 1 or 2; a bool is 0 or 2."""
        if isinstance(verbose, bool):
            return cls.FULL if verbose else cls.QUIET
        if isinstance(verbose, numbers.Integral) and verbose in (cls.QUIET, cls.SUMMARY, cls.FULL):
            return int(verbose)
        raise cls.InvalidVerbosityError(
            f"A verbosity is 0 (quiet), 1 (summary) or 2 (full), or a bool, "
            f"not {verbose!r}."
        )
