"""Reproduce the pre-test attribution pilot on one seeded image per validation subgroup."""
from PIL import ImageFilter
import pandas as pd
from phase2.analysis import setup,Scorer,load_data,select_sample,text_conditions,integrated_gradients,OUT
setup()
scorer=Scorer()
ds,metadata=load_data('validation')
rows=[]
for row in select_sample(metadata,1).itertuples():
    canvas=scorer.canvas(ds[row.idx]['image'])
    edited=text_conditions(canvas,row.label_corrected)[0]['misleading_text']
    for steps in [128,256]:
        _,diagnostic=integrated_gradients(scorer,edited,row.label_corrected,steps,
                                         edited.filter(ImageFilter.GaussianBlur(radius=12)))
        rows.append(dict(image_id=row.image_id,group=row.group,reference='Gaussian blur radius 12',**diagnostic))
        print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(OUT/'tables/validation_pilot.csv',index=False)
