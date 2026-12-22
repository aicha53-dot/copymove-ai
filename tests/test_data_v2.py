"""Integration tests require the real local V2 artifacts."""
from pathlib import Path
import sys, json, unittest
from unittest.mock import patch
import pandas as pd
import torch
from torch.utils.data import DataLoader
import numpy as np
from src.dataset_v2 import ImageDatasetV2, balanced_weights, transform, CFG
from src.pipeline import ImageDataset
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from audit_v2 import OUT, AUD, CA, read, sha, cv2, binary
from casia_v2 import pairs, decode_mask
from merge_v2 import validate, reserve, CAS
from verify_data_v2 import check_mask


class TestDataV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df=read(OUT/'unified_v2.csv')
        cls.active=cls.df[cls.df.split!='excluded']
        cls.train=read(OUT/'experiment_B.csv')

    def test_allowlist(self):
        mapping=pairs()
        positives=self.active[(self.active.dataset==CAS)&(self.active.label==1)]
        self.assertEqual(len(set(mapping.values())),991)
        for r in positives.itertuples():
            self.assertEqual(mapping[Path(r.image_path).stem],r.original_id)
        neg=self.active[(self.active.dataset==CAS)&(self.active.label==0)]
        self.assertEqual(set(neg.original_id),set(positives.original_id))
        self.assertTrue(neg.original_id.is_unique)

    def test_raw_planes(self):
        r=self.train[(self.train.dataset==CAS)&(self.train.label==1)].iloc[0]
        m=cv2.imread(str(CA/'GT_Mask'/(Path(r.image_path).stem+'.png')),-1)
        s,d=decode_mask(m)
        np.testing.assert_array_equal(d,m[:,:,2]//255)
        np.testing.assert_array_equal(s|d,cv2.imread(r.mask_union_path,-1))
        with self.assertRaises(ValueError):
            decode_mask(np.zeros_like(m))

    def test_masks(self):
        for r in self.active.groupby(['dataset','label']).head(4).itertuples():
            check_mask(r)
        for x in [np.zeros((4,4)),np.full((4,4),2),np.ones((4,3))]:
            with self.assertRaises(ValueError):
                binary(x,(4,4))

    def test_no_leak(self):
        validate(self.df)
        self.assertTrue(read(AUD/'cross_partition_candidates.csv').empty)
        altered=self.df.copy()
        altered.loc[altered.index[0],'split']='reserve'
        with self.assertRaises(ValueError):
            validate(altered)

    def test_partitions(self):
        c=self.active[self.active.dataset==CAS]
        self.assertEqual(reserve(c.scene_id.iloc[::-1]),set(c[c.split=='reserve'].scene_id))
        self.assertEqual(set(self.active[self.active.dataset=='COVERAGE'].split),{'external'})
        self.assertFalse(self.train.dataset.eq('COVERAGE').any())
        self.assertEqual(set(self.train.split),{'train'})
        self.assertEqual(set(self.train[self.train.dataset==CAS].sample_id),set(c[c.split=='train'].sample_id))

    def test_lock(self):
        for name,digest in json.loads((AUD/'manifest_sha256.json').read_text()).items():
            self.assertEqual(sha(OUT/name),digest)
        inventory=json.loads((ROOT/'results/environment/integrity_check.json').read_text())
        for path,info in inventory['files'].items():
            self.assertEqual(sha(ROOT/path),info['before'])

    def test_legacy_compatibility(self):
        old=pd.read_csv('data/processed/manifest.csv',keep_default_na=False).iloc[:1]
        new=self.active[self.active.image_path==old.iloc[0].image]
        for x,y in zip(ImageDataset(ROOT,old)[0],ImageDatasetV2(ROOT,new)[0][:3]):
            torch.testing.assert_close(x,y)

    def test_experiments(self):
        a=read(OUT/'experiment_A.csv')
        self.assertEqual(len(a),2198)
        self.assertEqual(set(a.sample_id),set(self.train[self.train.dataset=='CoMoFoD'].sample_id))
        self.assertEqual(set(self.train[self.train.dataset==CAS].label),{0,1})
        for data in [a,self.train]:
            self.assertGreater(len(ImageDatasetV2(ROOT,data)),0)
            self.assertTrue(torch.isfinite(balanced_weights(data)).all())

    def test_real_training_batches(self):
        for filename in ('experiment_A.csv','experiment_B.csv'):
            frame=read(OUT/filename)
            part=frame.groupby(['dataset','label']).head(2)
            n=len(part)
            x,y,v,label=next(iter(DataLoader(ImageDatasetV2(ROOT,part),batch_size=n,num_workers=0)))
            self.assertEqual(set(label.tolist()),{0,1})
            self.assertEqual(n,4 if filename=='experiment_A.csv' else 8)
            self.assertTrue(torch.equal(y.flatten(1).any(1),label.bool()))
            if torch.cuda.is_available():
                tensors=[t.to('cuda') for t in (x,y,v,label)]
                self.assertTrue(all(t.is_cuda and torch.isfinite(t).all() for t in tensors))
                torch.cuda.synchronize()

    def test_train_only(self):
        for split in ['val','test','external','reserve','robustness']:
            with self.assertRaises(ValueError):
                ImageDatasetV2(ROOT,self.active[self.active.split==split].head(1),augment=True)
        with self.assertRaises(ValueError):
            ImageDatasetV2(ROOT,self.df[self.df.split=='excluded'].head(1))
        with self.assertRaises(ValueError):
            ImageDatasetV2(ROOT,self.train.head(1).assign(label=2))

    def test_synchronization(self):
        part=self.train[self.train.label==1].head(1)
        normal=ImageDatasetV2(ROOT,part)[0]
        with patch('src.dataset_v2.torch.rand',return_value=torch.tensor(0.)):
            flipped=ImageDatasetV2(ROOT,part,augment=True)[0]
        for x,y in zip(normal[:3],flipped[:3]):
            torch.testing.assert_close(x.flip(-1),y)

    def test_filters(self):
        part=self.train[self.train.label==1].head(1)
        ref=ImageDatasetV2(ROOT,part)[0][1]
        for mode in CFG['modes']:
            x,y,_,_=ImageDatasetV2(ROOT,part,mode=mode)[0]
            self.assertTrue(torch.isfinite(x).all())
            torch.testing.assert_close(ref,y)

    def test_batches(self):
        data=self.active[self.active.split.isin(['train','external'])].groupby(['dataset','label']).head(4)
        count=0
        for x,y,v,label in DataLoader(ImageDatasetV2(ROOT,data),batch_size=4,num_workers=0):
            self.assertEqual(tuple(x.shape),(4,3,256,256))
            self.assertEqual(tuple(y.shape),(4,1,256,256))
            self.assertTrue(torch.isfinite(x).all() and x.min()>=0 and x.max()<=1)
            self.assertTrue(((y==0)|(y==1)).all() and (y<=v).all())
            self.assertTrue(torch.equal(y.flatten(1).any(1),label.bool()))
            if torch.cuda.is_available():
                for t in [x,y,v,label]:
                    self.assertTrue(t.cuda().is_cuda)
                torch.cuda.synchronize()
            count+=1
        self.assertEqual(count,6)
