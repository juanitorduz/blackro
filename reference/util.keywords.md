# util.keywords()

Read the keywords that a BlackJAX function takes.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/util.py#L275-L293)

``` python
util.keywords(
    function,
    skip=1,
)
```

## Parameters

`function: Callable[…, Any]`  
For example `blackjax.nuts.differentiable`, the constructor behind `blackjax.nuts`.

`skip: int = 1`  
Number of leading parameters to leave out. The first one is the log density.

## Returns

`dict`  
Maps the name of every named parameter to whether it has no default. `*args` and `**kwargs` are left out.
