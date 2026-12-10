import pandas as pd

source = "results/OASIS_ON_IXI/TransMorph_OASIS_on_IXI_Test.csv"
table = pd.read_csv(source, sep=";", header=1, index_col=0)

table.to_csv(
    "TransMorph_OASIS_on_IXI_Test_table.csv",
    sep=";",
    index=True
)