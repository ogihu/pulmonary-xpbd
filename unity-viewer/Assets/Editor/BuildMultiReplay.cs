using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEditor.Build.Reporting;
using UnityEngine;
using System.IO;
public static class BuildMultiReplay {
 public static void Run(){
  var scene=EditorSceneManager.NewScene(NewSceneSetup.EmptyScene,NewSceneMode.Single);
  new GameObject("Saved comparison").AddComponent<MultiPatientReplay>();
  Directory.CreateDirectory("Assets/Scenes");
  EditorSceneManager.SaveScene(scene,"Assets/Scenes/Comparison.unity");
  PlayerSettings.productName="XPBD Saved Result Comparison";
  PlayerSettings.defaultScreenWidth=1600;PlayerSettings.defaultScreenHeight=900;
  PlayerSettings.fullScreenMode=FullScreenMode.Windowed;
  var shader=Shader.Find("XPBDReplay/VertexError");
  if(shader==null)throw new System.Exception("Missing shader");
  // A serialized material ensures the shader is included in the player.
  Directory.CreateDirectory("Assets/Resources");
  if(AssetDatabase.LoadAssetAtPath<Material>("Assets/Resources/ReplayMaterial.mat")==null)AssetDatabase.CreateAsset(new Material(shader),"Assets/Resources/ReplayMaterial.mat");
  AssetDatabase.SaveAssets();
  string orderBuild=System.Environment.GetEnvironmentVariable("MULTI_COMPARISON_BUILD");
  string exe=string.IsNullOrEmpty(orderBuild)?"Build/MultiPatientComparison.exe":Path.Combine(orderBuild,"MultiPatientComparison.exe");
  Directory.CreateDirectory(Path.GetDirectoryName(exe));
  var report=BuildPipeline.BuildPlayer(new BuildPlayerOptions{scenes=new[]{"Assets/Scenes/Comparison.unity"},locationPathName=exe,target=BuildTarget.StandaloneWindows64,options=BuildOptions.Development});
  File.WriteAllText(string.IsNullOrEmpty(orderBuild)?"build_result.json":Path.Combine(orderBuild,"build_result.json"),"{\"result\":\""+report.summary.result+"\",\"errors\":"+report.summary.totalErrors+"}");
  if(report.summary.result!=BuildResult.Succeeded)throw new System.Exception("Build failed");
 }
}
