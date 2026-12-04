import jax.numpy as jnp
from equinox.nn._stateful import (
    State,
    StateIndex,
    _Sentinel,
    _sentinel,
    _state_error,
    _Value,
    jtu,
)


def _State_set(self, item: StateIndex[_Value], value: _Value) -> "State":
    """为 [`equinox.nn.StateIndex`][] 设置新值，并**返回更新后的状态**。

    **Arguments:**

    - `item`：一个 [`equinox.nn.StateIndex`][]。
    - `value`：该索引关联的新值。

    **Returns:**

    包含此次更新的新 [`equinox.nn.State`][] 对象。

    为防止误写 `state.set(item, value)` 而没有将返回结果赋给变量，旧对象（`self`）
    会失效。
    """
    if isinstance(self._state, _Sentinel):
        raise ValueError(_state_error)
    if type(item) is not StateIndex:
        raise ValueError("Can only use `eqx.nn.StateIndex`s as state keys.")
    # old_value = self._state[item.marker]
    value = jtu.tree_map(jnp.asarray, value)
    ## 为提高灵活性，注释掉以下代码
    # old_struct = jax.eval_shape(lambda: old_value)
    # new_struct = jax.eval_shape(lambda: value)
    # if tree_equal(old_struct, new_struct) is not True:
    #     old_repr = tree_pformat(old_struct, struct_as_array=True)
    #     new_repr = tree_pformat(new_struct, struct_as_array=True)
    #     raise ValueError(
    #         "Old and new values have different structures/shapes/dtypes. The old "
    #         f"value is {old_repr} and the new value is {new_repr}."
    #     )
    ## 被注释的代码到此结束
    state = self._state.copy()  # pyright: ignore
    state[item.marker] = value
    new_self = object.__new__(State)
    new_self._state = state
    self._state = _sentinel
    return new_self


State.set = _State_set  # ty:ignore[invalid-assignment]
