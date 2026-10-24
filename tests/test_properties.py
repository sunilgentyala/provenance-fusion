"""Executable scientific properties and independently enumerated checks."""
import unittest,itertools,random
from pufusion.core import Evidence,Link,fuse,deletion_envelope,decision,partitions
from pufusion.baselines import evidence_theory
from pufusion.calibration import binomial_upper,certify_threshold


class FusionProperties(unittest.TestCase):
    def test_exact_envelope_against_all_subsets(self):
        rng=random.Random(7)
        for n in range(2,9):
            for _ in range(20):
                v=[rng.random() for _ in range(n)]
                for b in range(min(3,n)):
                    actual=[]
                    for k in range(b+1):
                        for drop in itertools.combinations(range(n),k):
                            keep=[x for i,x in enumerate(v) if i not in drop]
                            actual.append(sum(keep)/len(keep))
                    lo,hi=deletion_envelope(v,b)
                    self.assertAlmostEqual(lo,min(actual));self.assertAlmostEqual(hi,max(actual))

    def test_duplicate_invariance(self):
        e=[Evidence('a','red',.2),Evidence('b','blue',.8),Evidence('c','green',.5)]
        original=fuse(e)
        self.assertEqual(original,fuse(e+[Evidence('z','red',.2)]*30))

    def test_permutation_invariance(self):
        e=[Evidence(str(i),str(i),p) for i,p in enumerate([.1,.3,.9,.4])]
        l=[Link('0','1',.7),Link('2','3',.4)]
        target=fuse(e,l)
        for order in itertools.permutations(e):self.assertEqual(target,fuse(order,list(reversed(l))))

    def test_partition_expansion_monotonicity(self):
        e=[Evidence(str(i),str(i),p) for i,p in enumerate([.01,.01,.7,.8])]
        l=[Link('0','1',.6)]
        a=fuse(e,l,0,(.55,));b=fuse(e,l,0,(.25,.55,.85))
        self.assertLessEqual(b.lower,a.lower);self.assertGreaterEqual(b.upper,a.upper)

    def test_budget_expansion_monotonicity(self):
        e=[Evidence(str(i),str(i),p) for i,p in enumerate([.1,.4,.7,.9])]
        a=fuse(e,budget=0);b=fuse(e,budget=1)
        self.assertLessEqual(b.lower,a.lower);self.assertGreaterEqual(b.upper,a.upper)

    def test_conditional_clean_score_containment(self):
        v=[.02,.6,.7,.8,.9]
        lo,hi=deletion_envelope(v,1)
        self.assertLessEqual(lo,sum(v[1:])/4);self.assertGreaterEqual(hi,sum(v[1:])/4)

    def test_vacuity(self):
        a=fuse([Evidence('a','a',.01)],budget=1)
        self.assertEqual((a.lower,a.upper),(0,1));self.assertEqual(decision(a),'defer')

    def test_empty_input(self):
        a=fuse([]);self.assertEqual((a.lower,a.upper),(0,1))

    def test_validation(self):
        for p in [float('nan'),float('inf'),-.1,1.1]:
            with self.assertRaises(ValueError):Evidence('a','x',p)
        with self.assertRaises(ValueError):fuse([Evidence('a','x',.5)], [Link('a','missing',.8)])
        with self.assertRaises(ValueError):fuse([Evidence('a','x',.5),Evidence('a','y',.7)])
        with self.assertRaises(ValueError):deletion_envelope([.2,.4],-1)

    def test_verified_links(self):
        e=[Evidence('a','a',.1),Evidence('b','b',.2)]
        _,p=partitions(e,[Link('a','b',.01,True)])
        self.assertEqual(len(p),1);self.assertEqual(len(p[0]),1)

    def test_cautious_simple_support_idempotence(self):
        self.assertAlmostEqual(evidence_theory([.8],True),evidence_theory([.8]*100,True))
        self.assertAlmostEqual(evidence_theory([.2,.8],True),.5)
        self.assertGreater(evidence_theory([.8]*5),evidence_theory([.8]))

    def test_binomial_bound(self):
        self.assertAlmostEqual(binomial_upper(0,100,.05),1-.05**(.01))
        self.assertEqual(binomial_upper(100,100),1.)

    def test_certificate_fallback(self):
        c=certify_threshold([0.,0.],[1,0],alpha=.01)
        self.assertTrue(c['all_block_fallback']);self.assertEqual(c['threshold'],-1.)

    def test_duplicate_with_link_remapping(self):
        e=[Evidence('a','a',.1),Evidence('b','b',.9),Evidence('c','c',.7)]
        links=[Link('a','b',.8)]
        self.assertEqual(fuse(e,links),fuse(e+[Evidence('copy','a',.1)],links+[Link('copy','b',.8)]))

    def test_empty_input_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):fuse([],budget=-1)

    def test_missing_lineage_can_exclude_true_group(self):
        # A numerical sensitivity envelope does not infer hidden ancestry.
        e=[Evidence('h','honest',.9)]+[Evidence(str(i),str(i),.01) for i in range(10)]
        a=fuse(e,[],budget=1)
        self.assertLess(a.upper,(.9+.01)/2)

    def test_common_wrong_scores_are_not_corrected(self):
        e=[Evidence(str(i),str(i),.01) for i in range(6)]
        a=fuse(e,budget=1)
        self.assertAlmostEqual(a.upper,.01)

    def test_containment_randomized(self):
        # Verified links pin the true partition for every threshold, so the
        # conditional assumptions hold by construction in each trial.
        rng=random.Random(2026)
        for trial in range(300):
            sizes=[rng.randint(1,5) for _ in range(rng.randint(3,7))]
            b=rng.randint(0,min(2,len(sizes)-1))
            bad=set(rng.sample(range(len(sizes)),rng.randint(0,b)))
            reports,links,clean=[],[],[]
            for g,size in enumerate(sizes):
                base=rng.random() if g not in bad else rng.choice([0.,1.,rng.random()])
                members=[Evidence(f'{trial}-{g}-{j}',f'p{trial}-{g}-{j}',base if j==0 else rng.random()) for j in range(size)]
                reports+=members
                links+=[Link(members[0].record_id,m.record_id,.5,True) for m in members[1:]]
                if g not in bad:clean.append(sum(m.risk for m in members)/size)
            if not clean:continue
            result=fuse(reports,links,b)
            target=sum(clean)/len(clean)
            self.assertEqual(result.partition_count,1)
            self.assertLessEqual(result.lower-1e-12,target);self.assertGreaterEqual(result.upper+1e-12,target)

    def test_budget_monotonicity_randomized(self):
        rng=random.Random(11)
        for _ in range(200):
            v=[rng.random() for _ in range(rng.randint(3,12))]
            previous=deletion_envelope(v,0)
            for b in range(1,len(v)):
                current=deletion_envelope(v,b)
                self.assertLessEqual(current[0],previous[0]+1e-12);self.assertGreaterEqual(current[1],previous[1]-1e-12)
                previous=current

    def test_bounded_group_influence(self):
        rng=random.Random(10)
        for n in range(2,20):
            v=[rng.random() for _ in range(n)]
            self.assertLessEqual(abs(sum(v)/n-sum(v[1:])/(n-1)),1/n+1e-12)

    def test_one_forged_link_can_make_envelope_vacuous(self):
        # A merge at a low threshold gives a one-group hypothesis. Deleting its only group
        # leaves nothing, so the family envelope is [0,1] even though the true partition is in the family.
        e=[Evidence('a','a',.1),Evidence('b','b',.2),Evidence('c','c',.1),Evidence('d','d',.1)]
        links=[Link('c','d',1.,True),Link('a','c',.6),Link('b','c',.6)]
        r=fuse(e,links,1)
        self.assertEqual((r.lower,r.upper),(0.,1.));self.assertEqual(decision(r),'defer')
        self.assertEqual(r.min_groups,1)
        honest=fuse(e,[Link('c','d',1.,True)],1)
        self.assertLess(honest.upper,.5)

    def test_extra_hypotheses_never_narrow_the_interval(self):
        rng=random.Random(5)
        for _ in range(100):
            n=rng.randint(3,7);e=[Evidence(str(i),str(i),rng.random()) for i in range(n)]
            links=[Link(str(i),str(j),rng.random()) for i in range(n) for j in range(i+1,n) if rng.random()<.3]
            narrow=fuse(e,links,1,(.55,));wide=fuse(e,links,1,(.25,.55,.85))
            self.assertLessEqual(wide.lower,narrow.lower+1e-12);self.assertGreaterEqual(wide.upper,narrow.upper-1e-12)


if __name__=='__main__':unittest.main()
