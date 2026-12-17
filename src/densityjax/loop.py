import jax
import jax.numpy as jnp
import jax.scipy.signal


def recurrence(f, init, *xs, length=None, reverse=False):
    """
    Run a p-th order recurrence with jax.lax.scan.

    Starting from p known values, each new value is computed from the
    previous p values plus optional per-step inputs::

        x[t] = f(lags, *inputs[t])   where lags = [x[t-1], x[t-2], ..., x[t-p]]

    Parameters
    ----------
    f : function
        Called as ``f(lags, *inputs_t)`` and should return the new value.
        ``lags`` has shape (p, ...) and is ordered nearest first:
        ``lags[0]`` is x[t-1], so ``phi @ lags`` is an AR(p) mean.
    init : array or pytree
        The p starting values, in time order, shape (p, ...). A pytree
        (e.g. a dict) updates several series together; ``f`` then receives
        and returns that same structure.
    *xs : arrays, optional
        Input arrays, each of shape (n, ...). Step i passes
        ``xs[0][i], xs[1][i], ...`` to ``f`` as extra arguments.
    length : int, optional
        Number of steps n. Only needed when no ``xs`` are given.
    reverse : bool, default False
        Run backward in time. ``init`` is then the last p values and
        ``lags[0]`` is x[t+1]. The result is still in time order.

    Returns
    -------
    series : array or pytree
        The full series in time order, ``init`` included, shape (p + n, ...).

    See Also
    --------
    recurrence_aux : the same, for an ``f`` that also returns a result per
        step that is collected but not fed back.

    Examples
    --------
    Fibonacci numbers:

    >>> recurrence(lambda lags: lags[0] + lags[1], jnp.array([0, 1]), length=6).tolist()
    [0, 1, 1, 2, 3, 5, 8, 13]
    """
    f_aux = lambda lags, *x_t: (f(lags, *x_t), None)
    series, _ = recurrence_aux(f_aux, init, *xs, length=length, reverse=reverse)
    return series


def recurrence_aux(f, init, *xs, length=None, reverse=False):
    """
    Run a p-th order recurrence with jax.lax.scan, collecting a result per step.

    Like ``recurrence``, but ``f`` returns ``(new_value, aux)``. The new
    value is fed back as the nearest lag of the next step. The aux values
    are not fed back; they are stacked over the steps and returned, e.g.
    the log-likelihood term of each observation in a Kalman filter::

        x[t], aux[t] = f(lags, *inputs[t])   where lags = [x[t-1], ..., x[t-p]]

    Parameters
    ----------
    f : function
        Called as ``f(lags, *inputs_t)`` and should return
        ``(new_value, aux)``. ``lags`` is as in ``recurrence``; ``aux`` may
        be an array or a pytree.
    init, *xs, length, reverse
        As in ``recurrence``.

    Returns
    -------
    series : array or pytree
        The full series in time order, ``init`` included, shape (p + n, ...).
    aux : array or pytree
        The stacked aux values in time order, shape (n, ...).

    See Also
    --------
    recurrence : the same, for an ``f`` that returns only the new value.

    Examples
    --------
    Doubling, with the previous value as the aux result:

    >>> series, aux = recurrence_aux(lambda lags: (2 * lags[0], lags[0]), jnp.array([1]), length=3)
    >>> series.tolist(), aux.tolist()
    ([1, 2, 4, 8], [1, 2, 4])
    """
    tmap = jax.tree.map
    window = init if reverse else tmap(lambda a: jnp.asarray(a)[::-1], init)

    def step(window, x_t):
        new, aux = f(window, *x_t)
        window = tmap(lambda w, n: jnp.concatenate([jnp.asarray(n)[None], w[:-1]]), window, new)
        return window, (new, aux)

    _, (new, aux) = jax.lax.scan(step, window, xs, length=length, reverse=reverse)
    series = tmap(lambda i, n: jnp.concatenate([n, i] if reverse else [i, n]), init, new)
    return series, aux


def lagged_sum(kernel, x, first_lag=0, method="direct"):
    """
    Weighted sum of earlier input values (a causal convolution).

    Each output is a fixed weighted sum of past values of x. Nothing is fed
    back, so all time points are computed at once::

        y[t] = kernel[0] * x[t - first_lag] + kernel[1] * x[t - first_lag - 1] + ...

    Values of x before its start count as 0.

    Parameters
    ----------
    kernel : array
        The weights, shape (..., d). ``kernel[0]`` is the weight for lag
        ``first_lag``, ``kernel[1]`` for lag ``first_lag + 1``, and so on.
    x : array
        The input series, shape (..., T). Time is the last axis (in
        ``recurrence`` it is the first).
    first_lag : int, default 0
        How many of the most recent steps to skip. Must be a non-negative Python 
        int 0 includes x[t] itself; use 1 to predict x[t] from its past only.
    method : {"direct", "fft"}, default "direct"
        Use "fft" for kernels with hundreds of entries: much faster, same
        result up to rounding.

    Returns
    -------
    array
        y, with the same length T as x along the last axis. Leading axes of
        ``kernel`` and ``x`` broadcast: kernel (d,) with x (G, T) applies one
        kernel to G series; kernel (G, d) with x (T,) applies G kernels to
        one series; kernel (G, d) with x (G, T) applies kernel g to series g.

    Notes
    -----
    The first ``first_lag + d - 1`` values are partial sums that include the
    zeros before the start of x. Drop them when fitting if that matters.

    Examples
    --------
    Each input leaves a half-size echo one step later:

    >>> x = jnp.array([1., 0, 0, 0, 2, 0])
    >>> lagged_sum(jnp.array([1., 0.5]), x).tolist()
    [1.0, 0.5, 0.0, 0.0, 2.0, 1.0]

    With ``first_lag=1``, the same echo starts one step later:

    >>> lagged_sum(jnp.array([1., 0.5]), x, first_lag=1).tolist()
    [0.0, 1.0, 0.5, 0.0, 0.0, 2.0]
    """
    if first_lag < 0:
        raise ValueError(f"first_lag must be >= 0, got {first_lag}")
    
    T = x.shape[-1]

    def one(k, row):
        k = jnp.concatenate([jnp.zeros(first_lag, k.dtype), k])
        full = jax.scipy.signal.convolve(row, k, mode="full", method=method,
                                         precision=jax.lax.Precision.HIGHEST)
        return full[:T]

    return jnp.vectorize(one, signature="(d),(t)->(t)")(kernel, x)
