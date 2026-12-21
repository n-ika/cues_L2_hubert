### Creates continuum of stimuli manipulated for pitch and VOT
### Provide the baseline, step size (f0 in Hz, VOT in ms), and number of steps for each dimension
### This creates a user-specified contour - parameters and time landmarks are specific to these stim:
###
### Based on textgrid labeled with the following landmarks:
### start_asp: beginning of aspiration, beginning of stimulus
### end_asp: end of aspiration
### end_v1, end v2: end of first and second vowel
### end: end of stim  
###
### Pitch contour starts at the different continuum points, falls 10 Hz through the first vowel, 
### falls 10 Hz through the second vowel, then falls to the user-specified 'endf0' from the end of v2 to end.
###
### Then embeds each stim in carrier phrases with closure durations of target syllables 
### at user-specified values for baseline and number of steps.
###
### Written by Jessamyn Schertz, April 2013

##### USER INPUT #####

filename$ = "pu"
stimdir$ = "/Users/jessamyns/Documents/korea/per_kor/"
newdir$ = stimdir$ + "stim/"

## f0 range
f0_baseline = 215
f0_max = 334
f0_num_steps = 7
endf0 = 180

## VOT range
vot_baseline = 0
vot_max = 0.084
vot_num_steps = 7

## Closure duration range
closure_baseline = 0.025
closure_max = 0.125
closure_num_steps = 3

## Carrier phrases
carrier1$ = "carrier_1"
carrier2$ = "carrier_2"

#####################

f0_step = (f0_max - f0_baseline)/(f0_num_steps-1)
vot_step = (vot_max - vot_baseline)/(vot_num_steps-1)
closure_step = (closure_max - closure_baseline)/(closure_num_steps - 1)

carrier1 = Read from file... 'stimdir$''carrier1$'.wav
carrier2 = Read from file... 'stimdir$''carrier2$'.wav
sound = Read from file... 'stimdir$''filename$'.wav
tg = Read from file... 'stimdir$''filename$'.TextGrid
start_asp = Get time of point... 1 1
end_asp = Get time of point... 1 2
asp_dur = end_asp-start_asp
end_v1 = Get time of point... 1 3
end_v2 = Get time of point... 1 4
end = Get time of point... 1 5
total_dur = Get total duration
vdur = end_v1 - end_asp
call modify_pitch
select 'sound'
plus 'tg'
plus 'carrier1'
plus 'carrier2'
Remove

procedure modify_pitch
	for i from 0 to (f0_num_steps-1)
		select Sound 'filename$'
		manip = To Manipulation... 0.01 75 500
		pitchtier = Create PitchTier... anon 0 total_dur
		startpitch = round(f0_baseline + i*f0_step)
		Add point... end_asp startpitch
		Add point... end_v1 startpitch-10
		Add point... end_v2 startpitch-20
		Add point... end endf0
		plus Manipulation 'filename$'
		Replace pitch tier
		select Manipulation 'filename$'
		newpitch = Get resynthesis (overlap-add)
		call modify_vot
		select 'manip'
		plus 'pitchtier'
		plus 'newpitch'
		Remove
	endfor
endproc

procedure modify_vot
	for j from 0 to (vot_num_steps-1)
		select 'newpitch'
		manip_dur = To Manipulation... 0.01 75 500
		vot = vot_baseline + j*vot_step
		newdur = total_dur - (asp_dur-vot)
		newend = end - (asp_dur-vot)
		durtier = Create DurationTier... anon 0 newdur
		Add point... 0 1
		Add point... start_asp 1
		Add point... start_asp+0.000001 vot/asp_dur
		Add point... end_asp vot/asp_dur
		Add point... end_asp+0.000001 1
		plus 'manip_dur'
		Replace duration tier
		select 'manip_dur'
		newdur = Get resynthesis (overlap-add)
		vot = vot*1000
		vot = round(vot)
		vot$ = "'vot'"
		startpitch$ = "'startpitch'"
		call embed
		select 'manip_dur'
		plus 'durtier'
		plus 'newdur'
		plus 'embedded'
		Remove
	endfor
endproc

procedure embed
	for k from 0 to (closure_num_steps - 1)
		cdur = closure_baseline + k*closure_step
		if cdur == 0
			cdur = 0.001
		endif
		sil = Create Sound from formula... silence 1 0 cdur 44100 0
		select 'newdur'
		subsound = Extract part... start_asp newend rectangular 1.0 no
		select 'carrier2'
		carrier2_new = Copy... carrier2_new
		select 'carrier1'
		plus 'sil'
		plus 'subsound'
		plus 'carrier2_new'
		embedded = Concatenate
		select 'subsound'
		plus 'carrier2_new'
		plus 'sil'
		Remove
		closure = cdur*1000
		closure = round(closure)
		closure$ = "'closure'"
		newfilename$ = filename$ + "_" + vot$ + "_" + startpitch$ + "_" + closure$
		select 'embedded'
		Save as WAV file... 'newdir$''newfilename$'.wav
	endfor
endproc

procedure ramp
	end = Get end time
	rampdur = 0.05
	startRamp = end-rampdur
	Formula... if x > (startRamp)
		...then self * cos((x-startRamp)/'rampdur' * pi/2)
		...else self endif
	Save as WAV file... 'new_dir$''file$'.wav
endproc
