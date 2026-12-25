# names.ADJUSTED_MCLMC_MIN_STEPS

Smallest `target_num_integration_steps` that BlackJAX's adjusted MCLMC tuner can reach.

`names.ADJUSTED_MCLMC_MIN_STEPS: Final = 1.1`

It is BlackJAX's `_AVG_FLOOR`: the tuner keeps the step size below the trajectory length divided by it, so below it the step size goes to zero.
