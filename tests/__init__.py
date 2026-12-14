# Order-outcome lookups retry with a pause; tests don't wait for it.
import executor as _executor

_executor._sleep = lambda _s: None
