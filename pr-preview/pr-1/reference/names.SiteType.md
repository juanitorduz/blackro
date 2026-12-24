# names.SiteType

NumPyro site types that the package matches in a model trace.

Usage

[Source](https://github.com/juanitorduz/blackro/blob/main/blackro/names.py#L106-L124)

``` python
names.SiteType()
```

## Attributes

`SAMPLE: Final`  
`"sample"`, a `numpyro.sample` or `numpyro.factor` site.

`PLATE: Final`  
`"plate"`, a `numpyro.plate` site.

`PARAM: Final`  
`"param"`, a `numpyro.param` site.

`MUTABLE: Final`  
`"mutable"`, a `numpyro.mutable` site.
