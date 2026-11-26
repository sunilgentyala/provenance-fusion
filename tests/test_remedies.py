"""Executable checks for Proposition 4 (forged-link vacuity) and the forged-link remedies (revision, Nov 2026)."""
import unittest
from pufusion.core import Evidence, Link
from pufusion.remedies import fuse_variant, hypotheses


def reports(n):
    return [Evidence(f'r{i}', f'origin {i}', p) for i, p in enumerate([.1, .2, .7, .8, .9, .3][:n])]


class ForgedLinkVacuity(unittest.TestCase):
    def test_m0_minus_b_forged_links_are_necessary_and_sufficient(self):
        for m0 in range(3, 7):
            e = reports(m0); b = 1
            chain = lambda k: [Link(f'r{i}', f'r{i + 1}', .9) for i in range(k)]
            self.assertEqual((fuse_variant(e, chain(m0 - b), 'base').lower, fuse_variant(e, chain(m0 - b), 'base').upper), (0.0, 1.0))
            r = fuse_variant(e, chain(m0 - b - 1), 'base')
            self.assertFalse(r.lower == 0.0 and r.upper == 1.0)

    def test_single_forged_link_suffices_exactly_when_m0_equals_b_plus_one(self):
        e = reports(2)
        r = fuse_variant(e, [Link('r0', 'r1', .9)], 'base')
        self.assertEqual((r.lower, r.upper), (0.0, 1.0))
        e3 = reports(3)
        r3 = fuse_variant(e3, [Link('r0', 'r1', .9)], 'base')
        self.assertFalse(r3.lower == 0.0 and r3.upper == 1.0)


class Remedies(unittest.TestCase):
    def test_verified_only_ignores_unverified_links(self):
        e = reports(4)
        forged = [Link('r0', 'r1', .95), Link('r1', 'r2', .95), Link('r2', 'r3', .95)]
        self.assertEqual(fuse_variant(e, forged, 'verified'), fuse_variant(e, [], 'verified'))
        r = fuse_variant(e, forged, 'verified')
        self.assertFalse(r.lower == 0.0 and r.upper == 1.0)

    def test_floor_ignores_low_confidence_links_only(self):
        e = reports(4)
        low = [Link('r0', 'r1', .6), Link('r1', 'r2', .6), Link('r2', 'r3', .6)]
        high = [Link('r0', 'r1', .95), Link('r1', 'r2', .95), Link('r2', 'r3', .95)]
        self.assertFalse(fuse_variant(e, low, 'floor').upper == 1.0 and fuse_variant(e, low, 'floor').lower == 0.0)
        hv = fuse_variant(e, high, 'floor')
        self.assertEqual((hv.lower, hv.upper), (0.0, 1.0))

    def test_minm_discards_hypotheses_with_at_most_b_groups(self):
        e = reports(4)
        links = [Link('r0', 'r1', .3), Link('r1', 'r2', .3), Link('r2', 'r3', .3)]
        _, base_parts = hypotheses(e, links, 'base')
        _, minm_parts = hypotheses(e, links, 'minm')
        self.assertTrue(all(len(p) > 1 for p in minm_parts))
        self.assertLessEqual(len(minm_parts), len(base_parts))

    def test_no_remedy_changes_a_clean_instrumented_result(self):
        e = reports(4); links = [Link('r2', 'r3', 1.0, True)]
        base = fuse_variant(e, links, 'base')
        for v in ('floor', 'minm', 'verified', 'weighted', 'floor_minm'):
            r = fuse_variant(e, links, v)
            self.assertAlmostEqual(r.lower, base.lower); self.assertAlmostEqual(r.upper, base.upper)


if __name__ == '__main__':
    unittest.main()
