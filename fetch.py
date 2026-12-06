from Bio import Entrez

Entrez.email = ""

def fetch_articles(pmids):
    with Entrez.efetch(
        db="pubmed",
        id=",".join(pmids),
        retmode="xml"
    ) as handle:
        records = Entrez.read(handle)

    return records["PubmedArticle"]

def parse_article(record):
    citation = record["MedlineCitation"]
    article = citation["Article"]

    pmid = str(citation["PMID"])
    title = str(article["ArticleTitle"])

    abstract_dict = article.get("Abstract", {})
    abstract_sections = abstract_dict.get("AbstractText", [])
    abstract = " ".join(abstract_sections)

    date = article["Journal"]["JournalIssue"]["PubDate"]
    year = date.get("Year")

    return {
        "pmid": pmid,
        "title": title,
        "abstract": abstract,
        "year": year
    }