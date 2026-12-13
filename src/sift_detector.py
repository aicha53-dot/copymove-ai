"""Détection Copy-Move classique : une seule image RGB en entrée."""
import cv2
import numpy as np


def extract_features(rgb, max_side=512, nfeatures=1800):
    h, w = rgb.shape[:2]
    scale = min(1., max_side / max(h, w))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    # Correspondances à l'intérieur de la même image, pas avec l'original.
    neighbors = []
    if descriptors is not None and len(descriptors) >= 3:
        bf = cv2.BFMatcher(cv2.NORM_L2)
        neighbors = bf.knnMatch(descriptors, descriptors, k=min(12, len(descriptors)))
    return gray, keypoints, neighbors


def self_matches(keypoints, neighbors, ratio=.85, min_distance=18):
    pairs = set()
    for candidates in neighbors:
        distant = []
        for m in candidates:
            if m.queryIdx == m.trainIdx:
                continue
            a = np.array(keypoints[m.queryIdx].pt)
            b = np.array(keypoints[m.trainIdx].pt)
            if np.linalg.norm(a-b) >= min_distance:
                distant.append(m)
        if len(distant) < 2:
            continue
        a,b = distant[:2]
        if b.distance > 0 and a.distance < ratio*b.distance:
            pairs.add(tuple(sorted((a.queryIdx,a.trainIdx))))
    # Orienter les paires de façon cohérente (gauche -> droite).
    matches=[]
    for i,j in sorted(pairs):
        if keypoints[i].pt > keypoints[j].pt:
            i,j=j,i
        matches.append((i,j))
    return matches


def geometric_mask(gray, keypoints, matches, ransac_px=3.):
    mask = np.zeros(gray.shape, np.uint8)
    if len(matches) < 4:
        return 0, mask, []
    src = np.float32([keypoints[i].pt for i,j in matches])
    dst = np.float32([keypoints[j].pt for i,j in matches])
    cv2.setRNGSeed(42)
    matrix, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC,
        ransacReprojThreshold=ransac_px, maxIters=2000, confidence=.99, refineIters=10)
    if matrix is None or inliers is None or not np.isfinite(matrix).all():
        return 0, mask, []
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    # Écarter des transformations dégénérées ou excessives.
    if singular.min() < .35 or singular.max() > 3 or np.linalg.det(matrix[:, :2]) <= 0:
        return 0, mask, []
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 4:
        return 0, mask, []
    if min(np.linalg.norm(np.ptp(src[keep],axis=0)), np.linalg.norm(np.ptp(dst[keep],axis=0))) < 12:
        return 0, mask, []
    # Localisation approximative par supports locaux des points validés.
    accepted = [pair for pair,k in zip(matches,keep) if k]
    for i,j in accepted:
        for k in (i,j):
            kp = keypoints[k]
            center = tuple(round(v) for v in kp.pt)
            radius = int(np.clip(round(kp.size),6,22))
            cv2.circle(mask, center, radius, 1, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    return len(accepted), mask, accepted


def from_features(features, original_shape, ratio=.85, min_distance=18, ransac_px=3.):
    gray, keypoints, neighbors = features
    matches = self_matches(keypoints, neighbors, ratio, min_distance)
    score, mask, accepted = geometric_mask(gray,keypoints,matches,ransac_px)
    h,w = original_shape[:2]
    mask = cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    return score, mask, accepted, len(matches)


def predict(rgb, config):
    features = extract_features(rgb, config['max_side'],config['nfeatures'])
    score, mask, accepted, count = from_features(features,rgb.shape,config['ratio'],
        config['min_distance'],config['ransac_px'])
    # Comme U-Net, masque évalué indépendamment du seuil de classification.
    decision = int(score >= config['image_threshold'])
    return score, decision, mask, count
