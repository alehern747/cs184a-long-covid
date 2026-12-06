# cs184a-long-covid

# Long COVID Document Classifier

## Setup

After cloning the repository and constructing a virtual environment, install necessary dependencies with:

pip install -r requirements.txt


## Dataset

The project uses manually annotated publications from the NCBI Long COVID collection.

Source: https://ftp.ncbi.nlm.nih.gov/pub/lu/LongCovid/

The provided dataset is created using the current release: release_2026W38.tsv.


## Data Preprocessing

Before running the preprocessing script, preprocess.py, configure Entrez.email in fetch.py with your email address.

The script extracts all manually annotated publications, labeled Relevant or Irrelevant to Long COVID. The PMIDs of these publications are used to access corresponding metadata from PubMed and construct a new dataset. This dataset is cleaned for missing abstracts and publication years.

The resulting long_covid_dataset.csv contains the following columns:
    pmid        -   PubMed identifier
    title       -   Publication title
    abstract    -   Publication abstract
    year        -   Publication year
    long_covid  -   Binary relevance label


## Models

TF-IDF + Logistic Regression
PubMedBERT