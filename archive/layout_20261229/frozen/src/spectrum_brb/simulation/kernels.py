"""Isolated SA16 B-level development kernels; no diagnosis dependencies."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d


def load_protocol(path):
    c=json.loads(Path(path).read_text(encoding='utf-8'))
    if c.get('truth_field')!='fault_module_id' or not c.get('protocol_version','').startswith('sa16_'):
        raise ValueError('Not an SA16 protocol; legacy labels are not accepted')
    ids=[m['fault_module_id'] for m in c['modules']]
    if ids!=[f'SA16_{i:02d}' for i in range(1,17)]:
        raise ValueError('SA16 IDs/order must be complete and unique')
    if c['development_seed'] in c['reserved_formal_seeds']:
        raise ValueError('Development seed overlaps reserved formal seeds')
    for m in c['modules']:
        m.update(candidate_subnet=m['system_state'],parameter_evidence_level='B',
                 severity_mapping=c['severity_mapping'],generation_status='DEVELOPMENT_ONLY')
        if m['kernel_name'] not in DISPATCH:
            raise ValueError('Unregistered kernel')
    return c


def context(baseline):
    f=np.asarray(baseline['frequency'],float);r=np.asarray(baseline['rrs'],float)
    if len(f)!=len(r) or not np.all(np.diff(f)>0):raise ValueError('Invalid baseline grid')
    return dict(f=f,r=r,S=max(float(np.median((baseline['upper']-baseline['lower'])/2)),.01),
                df=float(np.median(np.diff(f))),x=f/f[-1],p=10**((r-np.median(r))/10),
                v=10**((r-np.median(r))/20))


def attenuator(c,p):return c['r']-p['value'],{}


def lowpass(c,p):
    fc=1.05*c['f'][-1];q=p['value']
    delta=-10*np.log10((1+(c['f']/(fc*(1-q)))**4)/(1+(c['f']/fc)**4))
    return c['r']+delta,dict(assumed_cutoff_hz=fc,assumed_order=2)


def first_mixer(c,p):
    return c['r']-10*np.log10((1+(.05+p['value'])*c['p'])/(1+.05*c['p'])),dict(healthy_compression=.05)


def warp(c,delta):
    # Outside the common valid interior these endpoint values are never evaluated.
    return np.interp(c['f']+delta,c['f'],c['r']),dict(displacement_hz=np.asarray(delta).tolist())


def reference_clock(c,p):return warp(c,p['value']*c['x'])


def clock_distribution(c,p):
    rng=np.random.default_rng(p['nuisance_seed'])
    e=gaussian_filter1d(rng.normal(size=len(c['r'])),5)
    e-=np.mean(e);e/=max(np.max(abs(e)),1e-12)
    y,extra=warp(c,p['value']*e)
    extra['correlation_sigma_scan_points']=5
    return y,extra


def lo_source(c,p):return warp(c,np.full(len(c['r']),p['value']))


def lo_conversion(c,p):
    healthy=np.tanh(1.0);changed=np.tanh(1-p['value'])
    return c['r']+20*np.log10(changed/healthy),dict(healthy_normalized_drive=1.0,transfer='tanh amplitude efficiency')


def cal_source(c,p):
    source_power_ratio=10**(p['value']/10)
    estimated_correction_gain=1/source_power_ratio
    # A distinct calibration process can be observationally identical to RF loss.
    return c['r']+10*np.log10(estimated_correction_gain),dict(
        source_power_ratio=source_power_ratio,estimated_correction_gain=estimated_correction_gain,
        assumed_calibration_sensitivity=-1.0,calibration_performed=True)


def cal_memory(c,p):
    knots=np.linspace(c['f'][0],c['f'][-1],9);e=np.zeros(9)
    node=int(np.random.default_rng(p['nuisance_seed']).integers(1,8));e[node]=p['value']
    return c['r']+np.interp(c['f'],knots,e),dict(table_knots_hz=knots.tolist(),damaged_node=node,interpolation='linear B surrogate')


def cal_switch(c,p):
    loss=10*np.log10(1+c['x']**2*(10**(p['value']/10)-1))
    return c['r']+loss,dict(calibration_propagation_sign=1,path_model='B normalized single-pole loss')


def if_amplifier(c,p):
    return c['r']-20*np.log10((1+(.05+p['value'])*c['v'])/(1+.05*c['v'])),dict(healthy_compression=.05,fixed_if=True)


def waveform(c):
    phase=np.arange(128)*2*np.pi/128
    return .4*c['v'][:,None]*np.sin(phase)[None,:]


def adc(c,p):
    v=waveform(c);q=p['value'];quant=np.round(v/q)*q
    rms=np.sqrt(np.mean(v*v,axis=1));qrms=np.sqrt(np.mean(quant*quant,axis=1))
    return c['r']+20*np.log10(np.maximum(qrms,1e-15)/rms),dict(probe_peak_normalized=.4,probe_phase_samples=128,quantizer='round; no clipping',healthy_reference='unquantized CW')


def rbw(c,p):
    detune=.2;bw=1-p['value']
    delta=-10/np.log(10)*((detune/bw)**2-detune**2)
    return c['r']+delta,dict(normalized_tone_detuning=detune,healthy_bandwidth=1.0,filter='Gaussian power exp(-(offset/BW)^2)')


def digital_gain(c,p):return c['r']+20*np.log10(1-p['value']),dict(gain_domain='linear amplitude')


def detector(c,p):
    v=waveform(c);rms=np.sqrt(np.mean(v*v,axis=1));meanabs=np.mean(abs(v),axis=1)
    biased=(1-p['value'])*rms+p['value']*meanabs
    return c['r']+20*np.log10(biased/rms),dict(probe_phase_samples=128,healthy_estimator='RMS',perturbed_estimator='RMS/mean-absolute mixture B')


def ema(v,a):
    z=v.copy()
    for i in range(1,len(v)):z[i]=a*z[i-1]+(1-a)*v[i]
    return z


def vbw(c,p):
    power=10**(c['r']/10);a0=.1;a=a0+p['value']
    return c['r']+10*np.log10(ema(power,a)/ema(power,a0)),dict(healthy_alpha=a0,changed_alpha=a,input_domain='detected linear power in scan order')


DISPATCH={f.__name__:f for f in [attenuator,lowpass,first_mixer,reference_clock,clock_distribution,
    lo_source,lo_conversion,cal_source,cal_memory,cal_switch,if_amplifier,adc,rbw,digital_gain,detector,vbw]}


def draw_parameters(m,c,severity_factor,strength,nuisance_seed):
    multipliers={'S':c['S'],'df':c['df'],'10^(S/10)-1':10**(c['S']/10)-1,
                 '10^(S/20)-1':10**(c['S']/20)-1}
    mult=multipliers.get(m['range_multiplier'],m['range_multiplier'])
    base={'attenuator':c['S'],'lowpass':.02,'first_mixer':10**(c['S']/10)-1,
          'reference_clock':.5*c['df'],'clock_distribution':.5*c['df'],'lo_source':.5*c['df'],
          'lo_conversion':.02,'cal_source':c['S'],'cal_memory':c['S'],'cal_switch':c['S'],
          'if_amplifier':10**(c['S']/20)-1,'adc':.004,'rbw':.1,'digital_gain':.01,'detector':.1,'vbw':.2}
    value=base[m['kernel_name']]*severity_factor*strength
    return dict(parameter_name=m['parameter_name'],unit=m['unit'],value=value,
                allowed_range=[float(a*mult) for a in m['range']],parameter_evidence_level='B',nuisance_seed=int(nuisance_seed))


def generate_kernel(m,c,p):
    if m['fault_module_id'] not in [f'SA16_{i:02d}' for i in range(1,17)]:raise ValueError('Unknown SA16 ID')
    y,extra=DISPATCH[m['kernel_name']](c,p)
    return y,extra


def constrain(y,c,p):
    reasons=[];valid=slice(2,-2)
    if not np.isfinite(y[valid]).all():reasons.append('NONFINITE')
    if not p['allowed_range'][0]-1e-12<=p['value']<=p['allowed_range'][1]+1e-12:reasons.append('PARAMETER_OUT_OF_RANGE')
    if np.max(abs(y[valid]-c['r'][valid]))>20*c['S']:reasons.append('RESPONSE_EXCEEDS_FROZEN_B_SAFETY_LIMIT')
    return y.copy(),reasons


def metrics(y,r):
    e=np.asarray(y)[2:-2]-np.asarray(r)[2:-2]
    return dict(mean_db=float(e.mean()),rms_db=float(np.sqrt(np.mean(e*e))),p95_abs_db=float(np.quantile(abs(e),.95)),
                shape_std_db=float(e.std()),difference_rms_db=float(np.sqrt(np.mean(np.diff(e)**2))))
