// Real CPU inference for the first (state) token of compact SharedWorld in eval mode.
const network = __BROWSER_WEIGHTS__, W = {};
for (const [key,b64] of Object.entries(network.weights)){
  const dv=new DataView(Uint8Array.from(atob(b64),c=>c.charCodeAt(0)).buffer);
  W[key]=Float32Array.from({length:dv.byteLength/4},(_,i)=>dv.getFloat32(4*i,true));
}
function layer(key,x){
  const w=W[key+'.weight'],bias=W[key+'.bias'],out=new Float32Array(w.length/x.length);
  for(let i=0,j=0; i<out.length; ++i){
    let total=bias?bias[i]:0;
    for(let k=0;k<x.length;++k) total+=w[j++]*x[k];
    out[i]=total;
  }
  return out;
}
function rms(key,x){
  const w=W[key+'.weight'],scale=1/Math.sqrt(x.reduce((a,b)=>a+b*b,0)/x.length+1e-6);
  return x.map((v,i)=>v*scale*w[i]);
}
function plus(x,y){return x.map((v,i)=>v+y[i])}
const sigmoid=x=>1/(1+Math.exp(-x));
function dockPolicy(state){
  let x=layer('state_encoder', Float32Array.from(state,(v,i)=>(Math.fround(v)-W.x_center[i])/W.x_scale[i]));
  for(const i of [0,1]){
    const b='blocks.'+i+'.',u=rms(b+'norm1',x),s=b+'sequence.';
    if(i===0){
      // With one position, each attention probability is 1. GQA repeats each value head twice.
      const v=layer(s+'qkv',u).slice(96);
      x=plus(x,layer(s+'proj',Float32Array.from({length:64},(_,j)=>v[16*(j>>5)+j%16])));
    }else{
      const h=layer(s+'in_proj',u);
      x=plus(x,layer(s+'out_proj',h.slice(0,64).map((f,j)=>(1-sigmoid(f))*Math.tanh(h[j+64])*sigmoid(h[j+128]))));
    }
    const m=b+'moe.experts.0.',z=layer(m+'up',rms(b+'norm2',x));
    x=plus(x,layer(m+'down',z.slice(0,128).map((v,j)=>v*sigmoid(v)*z[j+128])));
  }
  return Array.from(layer('policy',rms('norm',x)),(v,i)=>clamp(v*W.u_scale[i]+W.u_center[i],-1,1));
}
const dyn=network.dynamics;
const choices=Array.from({length:625},(_,i)=>[125,25,5,1].map(n=>(Math.floor(i/n)%5-2)*.5));
function mpcAxis(p,v,g){
  let best=Infinity,cmd=null;
  for (const a of choices){
    let x=p,w=v,cost=0;
    for(let t=0;t<4;++t){
      x=x+w*dyn[0][0]+a[t]*dyn[1][0];
      w=w*dyn[0][1]+a[t]*dyn[1][1];
      if(Math.abs(x)>1||Math.abs(w)>.4){cost=Infinity;break}
      cost+=(x-g)**2+.1*w*w+.0001*a[t]*a[t];
    }
    cost+=1.5*(x-g)**2+3*w*w;
    if(cost<best){best=cost;cmd=a[0]}
  }
  return cmd;
}
function advanceState(x,a,force){
  const next=x.slice();
  for(let j=0;j<2;j++){
    if(force){
      next[j+2]=.82*x[j+2]+.055*a[j]+force[j];
      next[j]+=next[j+2];
    }else{
      next[j]=x[j]+x[j+2]*dyn[0][0]+a[j]*dyn[1][0];
      next[j+2]=x[j+2]*dyn[0][1]+a[j]*dyn[1][1];
    }
  }
  return next;
}
function inRange(p){return p.every((v,i)=>Math.abs(v)<=((i===2||i===3)?.4:1))}
function liveRun(initial,key,force){
  let x=initial.slice(), imagined=x, reason='budget', mismatch=0;
  const actions=[],points=[x],errors=[];
  for(let i=1;i<=24;i++){
    const src=key==='open'?imagined:x;
    const a=key==='shared'?dockPolicy(x):[0,1].map(j=>key==='pd'?clamp(5*(x[j+4]-x[j])-4*x[j+2],-1,1):mpcAxis(src[j],src[j+2],src[j+4]));
    if(!a.every(Number.isFinite)){reason='invalid_plan';break}
    const expected=advanceState(x,a,null);
    if(!inRange(expected)){reason='predicted_limit';break}
    if(key==='open')imagined=advanceState(imagined,a,null);
    x=advanceState(x,a,i===2?force:[0,0]);
    const delta=Math.max(...x.map((v,j)=>Math.abs(v-expected[j])));
    mismatch=delta>.03?mismatch+1:0;
    points.push(x);actions.push(a);errors.push(delta);
    if(!inRange(x))reason='observation_limit';
    else if(mismatch>=2)reason='repeated_mismatch';
    else if(dist(x)<=.045&&Math.hypot(x[2],x[3])<=.035)reason='docked';
    if(reason!=='budget')break;
  }
  return {reason,success:reason==='docked',steps:actions.length,points,actions,errors};
}
function impulse(){
 const a=Number(el('angle').value)*Math.PI/180,mag=Number(el('force').value)/1000;
 return [mag*Math.cos(a),mag*Math.sin(a)];
}
function liveTrials(id){
  const start=DATA[id].nominal.shared.points[0],f=impulse();
  return Object.fromEntries(keys.map(k=>[k,liveRun(start,k,f)]));
}
