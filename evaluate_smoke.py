"""Reproduce the limited controlled + web-photo check with local base64 JSON inputs.

Inputs are not bundled with the deployed app; they may overlap model training data.
"""
from pathlib import Path
import argparse, base64, json
from app_support import decode_image
from inference import read_config, predict_scores, rank_scores

ROOT = Path(__file__).resolve().parent
CONTROLLED = {'Potato___Early_blight': 'Potato - Early Blight', 'Potato___Late_blight': 'Potato - Late Blight', 'Potato___healthy': 'Potato - Healthy', 'Corn_(maize)___Common_rust_': 'Corn - Common Rust', 'Apple___Apple_scab': 'Apple - Apple Scab', 'Tomato___Early_blight': 'Tomato - Early Blight'}
FIELD = {'Potato leaf early blight': 'Potato - Early Blight', 'Potato leaf late blight': 'Potato - Late Blight', 'Tomato Early blight leaf': 'Tomato - Early Blight', 'Corn rust leaf': 'Corn - Common Rust', 'Apple Scab Leaf': 'Apple - Apple Scab'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('controlled', type=Path)
    parser.add_argument('web_photos', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    import tensorflow as tf
    config=read_config(ROOT/'model_config.json'); labels=config['class_labels']
    model=tf.keras.models.load_model(ROOT/'model/classifier.keras',compile=False,safe_mode=True)
    exact = {x.replace(' \u2014 ', ' - '): x for x in labels}
    rows=[]
    for dataset,path,mapping in [('PlantVillage',args.controlled,CONTROLLED),('PlantDoc',args.web_photos,FIELD)]:
        for item in json.loads(path.read_text(encoding='utf-8')):
            target=exact[mapping[item['category'] if dataset=='PlantVillage' else item['path'].split('/')[1]]]
            image=decode_image(base64.b64decode(item['b64']))
            scores=predict_scores(model,image,config); r=rank_scores(labels,scores); ranking=[x['label'] for x in r['ranked'][:3]]
            rows.append({'dataset':dataset,'source_path':item['path'],'reference':target,'top_prediction':r['top']['label'],'top_score':round(r['top']['score']*100,4),'top3':ranking,'top1_match':r['top']['label']==target,'top3_match':target in ranking})
    for dataset in ['PlantVillage','PlantDoc']:
        matched=[x for x in rows if x['dataset']==dataset]; print(dataset, len(matched), 'top-1',sum(x['top1_match'] for x in matched),'top-3',sum(x['top3_match'] for x in matched))
    print('Parameters:',model.count_params())
    for row in rows:
        if row['dataset']=='PlantDoc': print(row['reference'],'->',row['top_prediction'],row['top_score'], row['top3_match'])
    args.out.write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')

if __name__ == '__main__': main()
