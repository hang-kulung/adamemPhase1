"""AdaMem adaptive gates: Importance scorer, Write-Back router and Read selector.

Stage 1 ports the inference path of the three frozen models from adamem_MLP. Nothing here
trains, refits scalers or changes thresholds.
"""
