# util.check_keywords()

Fail for a keyword that an entry does not take, and for a required one that is missing.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/0.1.0/blackro/util.py#L296-L326)

``` python
util.check_keywords(
    entry,
    given,
    allowed,
    required=(),
)
```

BlackJAX reports such a call only inside the compiled run.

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
