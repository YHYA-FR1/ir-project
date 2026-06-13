import ir_datasets

dataset = ir_datasets.load("beir/nq")

print("First 3 documents:")
for i, doc in enumerate(dataset.docs_iter()):
    print("=" * 80)
    print("ID:", doc.doc_id)
    print("TEXT:", doc.text[:300])
    if i == 2:
        break

print("\nFirst 3 queries:")
for i, query in enumerate(dataset.queries_iter()):
    print(query)
    if i == 2:
        break

print("\nFirst 3 qrels:")
for i, qrel in enumerate(dataset.qrels_iter()):
    print(qrel)
    if i == 2:
        break