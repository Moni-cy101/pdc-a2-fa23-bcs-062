"""Make a small test batch (like the grader's) from YOUR OWN train.txt.
Usage: python scripts/make_test_batch.py train.txt data/batch_test01.csv 1000
Never use test.txt or the reserved 10% for this."""
import csv, random, sys

src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1000
ids = [l.strip() for l in open(src) if l.strip()]
rows = random.Random(1).sample(ids, n)
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["image_id", "label"])
    for iid in rows:
        w.writerow([iid, iid.split("/")[0]])
print(f"wrote {n} rows to {dst}")
