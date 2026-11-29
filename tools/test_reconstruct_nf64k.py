from unittest import TestCase
from reconstruct_nf64k import select, reconstruct, git_blob


class ReconstructionTests(TestCase):
    def test_ties_ascending_union_and_ranked_padding(self):
        self.assertEqual(select([1, 5, 8, 6, 6, 1, 0], [5], 2, 4), [2, 3, 4, 5])

    def test_exact_boundary(self):
        self.assertEqual(select([2, 5, 9, 1], [0], 1, 2), [0, 2])

    def test_reject_bad_seed_or_impossible_alignment(self):
        for args in [([1, 2], [0, 0], 1, 2), ([1, 2], [2], 1, 2), ([1, 2], [], 1, 3)]:
            with self.assertRaises(ValueError):
                select(*args)

    def test_reject_unpinned_ranking(self):
        with self.assertRaisesRegex(ValueError, "ranking pin"):
            reconstruct(b"not a ranking", b"")

    def test_blob_identity(self):
        self.assertEqual(git_blob(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391")
