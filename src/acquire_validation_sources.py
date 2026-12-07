"""Inspect official open repositories; never execute downloaded research code."""
from pathlib import Path
import hashlib
import json
import requests
import zipfile

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'01_원본데이터'/'06_추가공개자료'


def get_json(url, destination):
    response=requests.get(url,timeout=60);response.raise_for_status()
    result=response.json()
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


def download(url,path,md5):
    response=requests.get(url,timeout=180);response.raise_for_status()
    blob=response.content
    if hashlib.md5(blob).hexdigest()!=md5:raise ValueError('Repository checksum mismatch')
    path.write_bytes(blob)
    return {'filename':path.name,'bytes':len(blob),'md5':md5,'sha256':hashlib.sha256(blob).hexdigest(),'url':url}


def unpack(path,destination):
    destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target=(destination/member.filename).resolve()
            if not target.is_relative_to(destination.resolve()):raise ValueError('Unsafe ZIP member')
        archive.extractall(destination)


def main():
    doi='doi:10.48804/3SI2PR'
    folder=BASE/'KU_Leuven_3SI2PR'
    metadata=get_json('https://rdr.kuleuven.be/api/datasets/:persistentId/?persistentId='+doi,folder/'repository_metadata.json')
    version=metadata['data']['latestVersion']
    summary={'doi':doi,'license':version.get('license'),'termsOfUse':version.get('termsOfUse'),
        'files':[{'id':f['dataFile']['id'],'filename':f['dataFile']['filename'],
            'bytes':f['dataFile']['filesize'],'restricted':f.get('restricted',False),
            'directory':f.get('directoryLabel'),'checksum':f['dataFile'].get('checksum')}
            for f in version['files']]}
    (folder/'inventory.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest=[]
    for item in summary['files']:
        if item['restricted'] or item['bytes']>30_000_000:continue
        path=folder/item['filename']
        manifest.append(download('https://rdr.kuleuven.be/api/access/datafile/'+str(item['id']),path,item['checksum']['value']))
        if path.suffix=='.zip':unpack(path,folder/'extracted'/path.stem)
    (folder/'download_manifest.json').write_text(json.dumps({'doi':doi,'species':'ovine','vessel':'carotid',
        'patient_matched_to_PULSE':False,'license':'MIT','files':manifest,
        'not_downloaded':['biax.zip (731 MB; pressure-diameter files acquired first)']},indent=2),encoding='utf-8')
    print(json.dumps({'doi':doi,'downloaded_files':len(manifest),'bytes':sum(f['bytes'] for f in manifest)},indent=2))
    other=BASE/'PLOS_Comparative_carotid_6956795'
    meta=get_json('https://api.figshare.com/v2/articles/6956795',other/'repository_metadata.json')
    print(json.dumps({'source':'PLOS carotid','license':meta.get('license'),'files':meta.get('files')},indent=2))


if __name__=='__main__':main()
