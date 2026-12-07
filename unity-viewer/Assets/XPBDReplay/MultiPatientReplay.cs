using System;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;
using System.Security.Cryptography;
using System.Collections;

// Saved trajectories, not a physics solver. Attach to an empty scene object.
public sealed class MultiPatientReplay : MonoBehaviour
{
    [Serializable] public class Manifest {
        public int patient,substeps,sweeps,frames,vertices,triangles; public bool export_validated;
        public float frame_dt_s,color_max_mm,deformation_scale,pressure_peak_mmhg,ramp_s;
        public string binary_sha256,probe_sha256,display_unit,title; public string[] color_orders; public string[] labels,method_notes;
        public float[] frame_total_percent,frame_shape_percent,trajectory_rms_percent;
    }
    [Serializable] public class Entry { public int patient,k; public string folder,manifest_sha256; }
    [Serializable] public class Catalog { public int version; public Entry[] entries; }
    Catalog catalog; Entry active; string dataRoot;
    string Hash(string path){using(var h=SHA256.Create())using(var s=File.OpenRead(path))return BitConverter.ToString(h.ComputeHash(s)).Replace("-","").ToLowerInvariant();}
    string SafeFolder(string folder){
        if(String.IsNullOrEmpty(folder)||Path.IsPathRooted(folder))throw new InvalidDataException("Catalog path");
        string root=Path.GetFullPath(dataRoot)+Path.DirectorySeparatorChar;
        string path=Path.GetFullPath(Path.Combine(dataRoot,folder));
        if(!path.StartsWith(root,StringComparison.OrdinalIgnoreCase))throw new InvalidDataException("Catalog path escapes root");
        return path;
    }
    void RefreshCatalog(){
        var next=JsonUtility.FromJson<Catalog>(File.ReadAllText(Path.Combine(dataRoot,"catalog.json")));
        if(next==null||next.version!=1||next.entries==null)throw new InvalidDataException("Catalog format");
        var seen=new System.Collections.Generic.HashSet<string>();
        foreach(var e in next.entries){if(e.patient<1||(e.k!=2&&e.k!=8)||!seen.Add(e.patient+"_"+e.k))throw new InvalidDataException("Catalog entry");SafeFolder(e.folder);}
        catalog=next;
    }
    void SwitchTo(Entry e){
        int keep=frame; Cleanup();selected=-1;clock=0;failure=null;active=e;
        try {Load();frame=Mathf.Clamp(keep,0,frames-1);Apply();}
        catch(Exception ex){failure="자료 검증 실패: "+ex.Message;Cleanup();Debug.LogError(ex);}
    }
    void SelectionGUI(){
        if(GUI.Button(new Rect(Screen.width-145,22,125,28),"자료 목록 새로고침")){
            try{RefreshCatalog();if(catalog.entries.Length>0)SwitchTo(catalog.entries[0]);else failure="아직 검증을 마친 자료가 없습니다.";}
            catch(Exception ex){failure=ex.Message;}
        }
        if(catalog==null)return;
        var patients=new System.Collections.Generic.List<int>();foreach(var e in catalog.entries)if(!patients.Contains(e.patient))patients.Add(e.patient);
        for(int i=0;i<patients.Count;i++){
            int p=patients[i];if(GUI.Button(new Rect(40+i*85,108,80,28),(active!=null&&active.patient==p?"● ":"")+"환자 "+p)){
                Entry chosen=null;foreach(var e in catalog.entries)if(e.patient==p){if(chosen==null)chosen=e;if(active!=null&&e.k==active.k){chosen=e;break;}}SwitchTo(chosen);
            }
        }
        if(active==null)return;
        for(int i=0;i<2;i++){int k=i==0?2:8;Entry found=null;foreach(var e in catalog.entries)if(e.patient==active.patient&&e.k==k)found=e;
            GUI.enabled=found!=null;if(GUI.Button(new Rect(Screen.width-230+i*105,108,100,28),(active.k==k?"● ":"")+"반복 "+k))SwitchTo(found);GUI.enabled=true;}
    }
    Manifest meta; string failure; Texture2D legend; Font font;
    System.Collections.Generic.List<GameObject> objects=new System.Collections.Generic.List<GameObject>();
    Mesh[] meshes; Material material; Vector3[][][] points; Color[][][] colors;
    int frames, frame; float dt, clock, maxError; bool playing;
    Camera view; bool ownsCamera;
    string[] labels;
    int selected=-1; int[] nodeIds; double[,,,] displacement;
    double Norm(int m,int t,int i,bool error){double sum=0;for(int a=0;a<3;a++){double v=displacement[m,t,i,a]-(error?displacement[0,t,i,a]:0);sum+=v*v;}return Math.Sqrt(sum);}
    int Pick(Vector2 mouse){float best=18*18;int chosen=-1;for(int m=0;m<meshes.Length;m++)for(int i=0;i<nodeIds.Length;i++){Vector3 p=view.WorldToScreenPoint(objects[m].transform.TransformPoint(points[m][frame][i]));if(p.z<=0)continue;float d=(new Vector2(p.x,Screen.height-p.y)-mouse).sqrMagnitude;if(d<best){best=d;chosen=i;}}return chosen;}
    static bool Finite(float x) { return !float.IsNaN(x)&&!float.IsInfinity(x); }
    void Start()
    {
        Application.runInBackground=true;
        dataRoot=Path.Combine(Application.streamingAssetsPath,"MultiComparison");
        string[] args=Environment.GetCommandLineArgs();int opt=Array.IndexOf(args,"-comparisonData");if(opt>=0&&opt+1<args.Length)dataRoot=Path.GetFullPath(args[opt+1]);
        try { RefreshCatalog();if(catalog.entries.Length==0){failure="아직 검증을 마친 자료가 없습니다.";return;} active=catalog.entries[0]; int pi=Array.IndexOf(args,"-comparisonPatient"),ki=Array.IndexOf(args,"-comparisonK"); if(pi>=0||ki>=0){if(pi<0||ki<0||pi+1>=args.Length||ki+1>=args.Length)throw new InvalidDataException("Specify patient and k together");int patient=int.Parse(args[pi+1]),k=int.Parse(args[ki+1]);active=null;foreach(var entry in catalog.entries)if(entry.patient==patient&&entry.k==k)active=entry;if(active==null)throw new InvalidDataException("Requested verified dataset unavailable");} Load(); if(Array.IndexOf(Environment.GetCommandLineArgs(), "-verifyAllFrames")>=0)StartCoroutine(CheckAndCapture()); } catch(Exception e) { failure="자료 검증 실패: "+e.Message; Debug.LogError("Replay rejected: "+e); Cleanup(); }
    }
    void Load()
    {
        string folder=SafeFolder(active.folder);string manifest=Path.Combine(folder,"manifest.json");
        if(Hash(manifest)!=active.manifest_sha256)throw new InvalidDataException("Manifest hash");
        string path=Path.Combine(folder,"trajectory.bin");
        meta=JsonUtility.FromJson<Manifest>(File.ReadAllText(Path.Combine(Path.GetDirectoryName(path),"manifest.json")));
        if(meta==null||meta.labels==null||meta.labels.Length!=4||meta.display_unit!="mm"||meta.deformation_scale!=1||meta.ramp_s<=0||meta.pressure_peak_mmhg<=0)throw new InvalidDataException("Manifest conditions");
        if(!meta.export_validated||meta.patient!=active.patient||meta.substeps!=64||meta.sweeps!=active.k||(meta.sweeps!=2&&meta.sweeps!=8)||meta.frame_total_percent==null||meta.frame_total_percent.Length!=192||meta.frame_shape_percent==null||meta.frame_shape_percent.Length!=192||meta.trajectory_rms_percent==null||meta.trajectory_rms_percent.Length!=4)throw new InvalidDataException("Comparison configuration");
        foreach(var values in new[]{meta.frame_total_percent,meta.frame_shape_percent,meta.trajectory_rms_percent})foreach(float value in values)if(!Finite(value)||value<0)throw new InvalidDataException("Invalid metric");
        Application.targetFrameRate=20;
        using(var hash=SHA256.Create())using(var stream=File.OpenRead(path)) {
            if(BitConverter.ToString(hash.ComputeHash(stream)).Replace("-","").ToLowerInvariant()!=meta.binary_sha256)throw new InvalidDataException("SHA256 mismatch");
        }
        labels=meta.labels; font=Font.CreateDynamicFontFromOSFont("Malgun Gothic",18);
        using(var b=new BinaryReader(File.OpenRead(path))) {
            if(new string(b.ReadChars(4))!="XPR1") throw new InvalidDataException("Wrong format");
            int methods=b.ReadInt32(); frames=b.ReadInt32(); int n=b.ReadInt32(), nt=b.ReadInt32(); dt=b.ReadSingle();
            if(methods!=meta.labels.Length||frames!=48||n<3||n>100000||nt<1||nt>300000||!Finite(dt)||Math.Abs(dt-1f/240f)>1e-8f)
                throw new InvalidDataException("Invalid dimensions/time");
            long expected=24L+12L*nt+16L*methods*frames*n;
            if(b.BaseStream.Length!=expected) throw new InvalidDataException("Incomplete file");
            if(frames!=meta.frames||n!=meta.vertices||nt!=meta.triangles||Math.Abs(dt-meta.frame_dt_s)>1e-8f)throw new InvalidDataException("Manifest dimensions/time mismatch");
            int[] triangles=new int[nt*3];
            for(int i=0;i<triangles.Length;i++){triangles[i]=b.ReadInt32();if(triangles[i]<0||triangles[i]>=n)throw new InvalidDataException("Triangle index");}
            points=new Vector3[methods][][]; colors=new Color[methods][][];
            Bounds bounds=new Bounds();bool first=true;
            for(int m=0;m<methods;m++) {
                points[m]=new Vector3[frames][];colors[m]=new Color[frames][];
                for(int t=0;t<frames;t++) {
                    points[m][t]=new Vector3[n];colors[m][t]=new Color[n];
                    for(int i=0;i<n;i++) {
                        var p=new Vector3(b.ReadSingle(),b.ReadSingle(),b.ReadSingle());
                        if(!Finite(p.x)||!Finite(p.y)||!Finite(p.z))throw new InvalidDataException("Nonfinite position");
                        points[m][t][i]=p;if(first){bounds=new Bounds(p,Vector3.zero);first=false;}else bounds.Encapsulate(p);
                    }
                }
            }
            float[][][] errors=new float[methods][][];
            for(int m=0;m<methods;m++){errors[m]=new float[frames][];for(int t=0;t<frames;t++){
                errors[m][t]=new float[n];for(int i=0;i<n;i++){float e=b.ReadSingle();if(!Finite(e)||e<0)throw new InvalidDataException("Invalid error");errors[m][t][i]=e;maxError=Mathf.Max(maxError,e);}
            }}
            var shader=Shader.Find("XPBDReplay/VertexError");if(shader==null)throw new InvalidDataException("Missing replay shader");
            if(Math.Abs(maxError-meta.color_max_mm)>1e-6f)throw new InvalidDataException("Color range mismatch");
            legend=new Texture2D(256,1);for(int x=0;x<256;x++)legend.SetPixel(x,0,Map(x/255f));legend.Apply();
            material=new Material(shader);meshes=new Mesh[methods];
            float span=Mathf.Max(bounds.size.x,Mathf.Max(bounds.size.y,bounds.size.z))*1.25f;
            for(int m=0;m<methods;m++){
                for(int t=0;t<frames;t++)for(int i=0;i<n;i++)colors[m][t][i]=m==0?new Color(.65f,.7f,.75f):Map(errors[m][t][i]/Mathf.Max(maxError,1e-20f));
                var go=new GameObject(labels[m]);go.transform.SetParent(transform,false);go.transform.localPosition=new Vector3((m-(methods-1)*0.5f)*span,0,0);
                objects.Add(go);
                meshes[m]=new Mesh{indexFormat=IndexFormat.UInt32};meshes[m].MarkDynamic();meshes[m].vertices=points[m][0];meshes[m].triangles=triangles;
                go.AddComponent<MeshFilter>().sharedMesh=meshes[m];go.AddComponent<MeshRenderer>().sharedMaterial=material;
            }
            if(view==null)view=Camera.main;if(view==null){var go=new GameObject("ReplayCamera");view=go.AddComponent<Camera>();ownsCamera=true;}
            view.orthographic=true;view.orthographicSize=Mathf.Max(span*.7f,span*2.2f/Mathf.Max(view.aspect,.1f));
            view.transform.position=transform.TransformPoint(bounds.center+new Vector3(0,0,-span*5));view.transform.LookAt(transform.TransformPoint(bounds.center));
            view.nearClipPlane=.01f;view.farClipPlane=span*20;view.clearFlags=CameraClearFlags.SolidColor;view.backgroundColor=new Color(.018f,.025f,.035f);
            string probe=Path.Combine(Path.GetDirectoryName(path),"node_probe.bin");
            using(var hash=SHA256.Create())using(var stream=File.OpenRead(probe))if(BitConverter.ToString(hash.ComputeHash(stream)).Replace("-","").ToLowerInvariant()!=meta.probe_sha256)throw new InvalidDataException("Probe hash");
            using(var r=new BinaryReader(File.OpenRead(probe))){
                if(new string(r.ReadChars(4))!="PRB1"||r.ReadInt32()!=n||r.BaseStream.Length!=8L+4L*n+8L*methods*frames*n*3)throw new InvalidDataException("Probe dimensions");
                nodeIds=new int[n];for(int i=0;i<n;i++){nodeIds[i]=r.ReadInt32();if(nodeIds[i]<0||(i>0&&nodeIds[i]<=nodeIds[i-1]))throw new InvalidDataException("Node mapping");}
                displacement=new double[methods,frames,n,3];for(int m=0;m<methods;m++)for(int t=0;t<frames;t++)for(int i=0;i<n;i++)for(int a=0;a<3;a++){double value=r.ReadDouble();if(double.IsNaN(value)||double.IsInfinity(value))throw new InvalidDataException("Probe nonfinite");displacement[m,t,i,a]=value;}
            }
            Apply();
        }
    }
    static Color Map(float x){x=Mathf.Clamp01(x);return x<.5f?Color.Lerp(new Color(.06f,.28f,.7f),new Color(.12f,.82f,.82f),x*2):Color.Lerp(new Color(.12f,.82f,.82f),new Color(1f,.22f,.12f),(x-.5f)*2);}
    void Apply(){for(int m=0;m<meshes.Length;m++){meshes[m].vertices=points[m][frame];meshes[m].colors=colors[m][frame];meshes[m].RecalculateBounds();}}
    void Update(){if(!playing||meshes==null)return;clock+=Time.unscaledDeltaTime;int steps=(int)(clock/.1f);if(steps>0){clock-=steps*.1f;frame=(frame+steps)%frames;Apply();}}
    GUIStyle Text(int size, Color color, TextAnchor align=TextAnchor.UpperLeft){return new GUIStyle(GUI.skin.label){font=font,fontSize=size,normal={textColor=color},alignment=align};}
    void OnGUI(){if(font!=null)GUI.skin.font=font;GUI.color=Color.white;
        SelectionGUI();if(failure!=null){GUI.Label(new Rect(20,155,Screen.width-40,100),failure);return;}if(meshes==null)return;
        Color ink=new Color(.9f,.94f,.97f),muted=new Color(.57f,.67f,.74f);
        if(Event.current.type==EventType.MouseUp&&Event.current.button==0&&Event.current.mousePosition.y>290&&Event.current.mousePosition.y<Screen.height-300){int chosen=Pick(Event.current.mousePosition);if(chosen>=0){selected=chosen;Event.current.Use();}}
        GUI.Label(new Rect(40,24,Screen.width-220,38),(String.IsNullOrEmpty(meta.title) ? "폐동맥 변형 · FEM 참조와 보정 결과 비교" : meta.title),Text(26,ink));
        GUI.Label(new Rect(40,70,Screen.width-80,28),string.Format("환자 {0:D2}    /    서브스텝 {1} · 반복 {2}    /    물리 시각 {3:F4} s    /    압력 {4:F2} mmHg",meta.patient,meta.substeps,meta.sweeps,(frame+1)*dt,meta.pressure_peak_mmhg*Mathf.Min((frame+1)*dt/meta.ramp_s,1)),Text(16,muted));
        GUI.color=new Color(.18f,.26f,.32f);GUI.DrawTexture(new Rect(40,110,Screen.width-80,1),Texture2D.whiteTexture);GUI.color=Color.white;
        for(int m=0;m<meshes.Length;m++) {
            float x=Screen.width*m/(float)meshes.Length;
            GUI.Label(new Rect(x+16,145,Screen.width/(float)meshes.Length-32,30),"("+(char)('a'+m)+")  "+labels[m].Replace("参照","참조"),Text(18,ink,TextAnchor.MiddleCenter));
            if(meta.method_notes!=null&&meta.method_notes.Length==meshes.Length)GUI.Label(new Rect(x+16,180,Screen.width/(float)meshes.Length-32,48),meta.method_notes[m],Text(14,muted,TextAnchor.UpperCenter));
            if(selected>=0){
                GUI.Label(new Rect(x+8,220,Screen.width/(float)meshes.Length-16,70),string.Format("절점 ID {0} (0부터) · 변위 크기 {1:F4} mm\n변위 xyz: {2:F4}, {3:F4}, {4:F4} mm\nFEM 대비 벡터 차이 크기 {5:F4} mm",nodeIds[selected],Norm(m,frame,selected,false),displacement[m,frame,selected,0],displacement[m,frame,selected,1],displacement[m,frame,selected,2],Norm(m,frame,selected,true)),Text(13,ink,TextAnchor.UpperCenter));
                Vector3 p=view.WorldToScreenPoint(objects[m].transform.TransformPoint(points[m][frame][selected]));GUI.Label(new Rect(p.x-12,Screen.height-p.y-14,24,28),"⊕",Text(24,Color.yellow,TextAnchor.MiddleCenter));
            }else GUI.Label(new Rect(x+8,230,Screen.width/(float)meshes.Length-16,40),"혈관을 클릭하면 같은 절점의 변위·오차 표시",Text(13,muted,TextAnchor.UpperCenter));
            GUI.Label(new Rect(x+8,Screen.height-285,Screen.width/(float)meshes.Length-16,82),m==0?"비교 기준\n회색은 오차 색상이 아닙니다":string.Format("현재 프레임 오차  {0:F3}%\n현재 모양 오차  {1:F3}%\n전체 48프레임 궤적 RMS  {2:F3}%",meta.frame_total_percent[m*frames+frame],meta.frame_shape_percent[m*frames+frame],meta.trajectory_rms_percent[m]),Text(15,ink,TextAnchor.MiddleCenter));
        }
        float legendWidth=400,legendX=(Screen.width-legendWidth)/2;
        GUI.Label(new Rect(legendX-100,Screen.height-190,legendWidth+200,28),"FEM 대비 절점 오차(mm) · 이 자료 내 공통 범위 · 환자별 범위 다름",Text(16,ink,TextAnchor.MiddleCenter));
        GUI.DrawTexture(new Rect(legendX,Screen.height-155,legendWidth,14),legend);
        for(int i=0;i<5;i++)GUI.Label(new Rect(legendX+i*100-35,Screen.height-136,70,25),(maxError*i/4).ToString("F4"),Text(13,muted,TextAnchor.MiddleCenter));
        GUI.Label(new Rect(20,Screen.height-98,Screen.width-40,25),"저장 궤적 재생 · 현재/전체 오차: 자유 절점 질량 가중 · 색상: 내강면 절점 오차(mm) · 변형 배율 1 · 출력 배율은 재계산 아님",Text(13,muted,TextAnchor.MiddleCenter));
        if(GUI.Button(new Rect(40,Screen.height-52,110,28),playing?"일시정지":"재생"))playing=!playing;
        int next=Mathf.RoundToInt(GUI.HorizontalSlider(new Rect(175,Screen.height-42,Screen.width-430,20),frame,0,frames-1));if(next!=frame){frame=next;clock=0;Apply();}
        GUI.Label(new Rect(Screen.width-230,Screen.height-53,210,30),string.Format("{0:00} / {1}  ·  느린 재생 10 fps",frame+1,frames),Text(14,muted));
    }
    IEnumerator CheckAndCapture(){
        string output=Path.Combine(Application.persistentDataPath,"MultiComparisonValidation",meta.patient+"_k"+meta.sweeps);Directory.CreateDirectory(output);
        foreach(int t in new[]{0,23,47}){frame=t;Apply();
            using(var b=new BinaryWriter(File.Create(Path.Combine(output,"mesh_frame_"+(t+1)+".bin")))) {
                foreach(var mesh in meshes)foreach(var p in mesh.vertices){b.Write(p.x);b.Write(p.y);b.Write(p.z);}
            }
            yield return null;yield return null;
            var rt=new RenderTexture(1600,900,24);view.targetTexture=rt;view.Render();RenderTexture.active=rt;
            var image=new Texture2D(1600,900,TextureFormat.RGB24,false);image.ReadPixels(new Rect(0,0,1600,900),0,0);image.Apply();
            File.WriteAllBytes(Path.Combine(output,"surface_frame_"+(t+1)+".png"),image.EncodeToPNG());
            view.targetTexture=null;RenderTexture.active=null;rt.Release();Destroy(rt);Destroy(image);
        }
        bool verifyAll=Array.IndexOf(Environment.GetCommandLineArgs(), "-verifyAllFrames")>=0;
        if(verifyAll) {
            using(var b=new BinaryWriter(File.Create(Path.Combine(output,"all_mesh_vertices.bin")))) {
                for(frame=0;frame<frames;frame++) {
                    Apply();
                    foreach(var mesh in meshes)foreach(var v in mesh.vertices){b.Write(v.x);b.Write(v.y);b.Write(v.z);}
                }
            }
            frame=0;Apply();
            using(var b=new BinaryWriter(File.Create(Path.Combine(output,"display_metrics.bin"))))for(int t=0;t<frames;t++)for(int m=0;m<meshes.Length;m++){b.Write(meta.frame_total_percent[m*frames+t]);b.Write(meta.frame_shape_percent[m*frames+t]);b.Write(meta.trajectory_rms_percent[m]);}
            frame=23;Apply();
            selected=nodeIds.Length/2;
            using(var b=new BinaryWriter(File.Create(Path.Combine(output,"probe_values.bin"))))for(int t=0;t<frames;t++)for(int m=0;m<meshes.Length;m++)for(int i=0;i<nodeIds.Length;i++){for(int a=0;a<3;a++)b.Write(displacement[m,t,i,a]);b.Write(Norm(m,t,i,false));b.Write(Norm(m,t,i,true));}
            var sp=view.WorldToScreenPoint(objects[0].transform.TransformPoint(points[0][frame][selected]));int picked=Pick(new Vector2(sp.x,Screen.height-sp.y));if(picked<0)throw new InvalidDataException("Selection failed");selected=picked;
            File.WriteAllText(Path.Combine(output,"probe_selection.json"),"{\"local_index\":"+selected+",\"node_id\":"+nodeIds[selected]+",\"frame\":24}");
            yield return null;
            ScreenCapture.CaptureScreenshot(Path.Combine(output,"comparison_ui.png"));
            for(int i=0;i<20;i++)yield return null;
        }
        File.WriteAllText(Path.Combine(output,"loaded.json"),"{\"loaded\":true,\"mesh_frames\":[1,24,48],\"binary_sha256\":\""+meta.binary_sha256+"\"}");
        Debug.Log("REPLAY_VALIDATED_LOAD");
        if(verifyAll)Application.Quit(0);
    }
    void Cleanup(){playing=false;maxError=0;foreach(var go in objects)if(go!=null){go.SetActive(false);Destroy(go);}objects.Clear();if(meshes!=null)foreach(var m in meshes)if(m!=null)Destroy(m);meshes=null;if(material!=null)Destroy(material);if(legend!=null)Destroy(legend);}
    void OnDestroy(){Cleanup();if(ownsCamera&&view!=null)Destroy(view.gameObject);}
}
