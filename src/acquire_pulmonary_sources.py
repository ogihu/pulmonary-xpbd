"""Download published pulmonary reference data/code with repository checksums."""
import json
from .acquire_validation_sources import BASE,get_json,download,unpack


def main():
    folder=BASE/'KU_Leuven_LGZZE4'
    meta=get_json('https://rdr.kuleuven.be/api/datasets/:persistentId/?persistentId=doi:10.48804/LGZZE4',folder/'repository_metadata.json')
    version=meta['data']['latestVersion'];files=[]
    if version['license']['name']!='MIT':raise ValueError('Review changed license')
    for f in version['files']:
        if f.get('restricted'):continue
        d=f['dataFile'];path=folder/d['filename']
        files.append(download('https://rdr.kuleuven.be/api/access/datafile/'+str(d['id']),path,d['checksum']['value']))
        if path.suffix=='.zip':unpack(path,folder/'extracted'/path.stem)
    (folder/'download_manifest.json').write_text(json.dumps({'doi':'10.48804/LGZZE4','license':'MIT',
        'scope':'pulmonary_ring_extension_and_support_computational_reference_not_PULSE_patient_validation','files':files},indent=2),encoding='utf-8')
    folder=BASE/'RoyalSociety_Postnatal_32088095'
    meta=get_json('https://api.figshare.com/v2/articles/32088095',folder/'repository_metadata.json');files=[]
    if meta['license']['name']!='CC BY 4.0':raise ValueError('Review changed license')
    for d in meta['files']:
        if d['size']>30_000_000:continue
        path=folder/d['name'];files.append(download(d['download_url'],path,d['computed_md5']))
        if path.suffix=='.zip':unpack(path,folder/'extracted'/path.stem)
    (folder/'download_manifest.json').write_text(json.dumps({'doi':'10.6084/m9.figshare.32088095.v1',
        'license':'CC BY 4.0','scope':'murine_pulmonary_development_simulation_reference_not_assumed_raw_inflation_data',
        'files':files},indent=2),encoding='utf-8')
    print('Pulmonary reference repositories downloaded and checksums verified')


if __name__=='__main__':main()
