# util.check_keywords()

Fail for a keyword that an entry does not take, and for a required one that is missing.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/util.py#L302-L333)

``` python
util.check_keywords(
    entry,
    given,
    allowed,
    required=(),
)
```

BlackJAX reports such a call when the sampler is built, which is inside the compiled run and names a function the caller never called. The entries call this when they are built.

## Parameters

`entry: str`  
Name of the entry, for the message.

`given: Iterable[str]`  
Keywords of the call.

`allowed: Iterable[str]`  
Keywords that the entry passes on.

`required: Iterable[str] = ()`  
Keywords that the call must have.

## Raises

`TypeError`  
If a keyword is not in `allowed`, or one of `required` is not in `given`.
